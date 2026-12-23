"""One message of my human is one row wherever its words are read back, every carrier of them is read, and each
row keeps its own author (review RV1W: Opus F1, Astra F4/F5, workflow #4/#5/#6/#11).

Each guard is checked both ways: one source under two carriers is one row while two messages with the same words
stay two; a carried corpus is read while its absence still says so; a reply target keeps its author in the
by-reference form while my human's row keeps theirs; one place snapshot serves a whole read.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests._bindings import save_bindings
from tests._safety_fixtures import legacy_living_form as _legacy_living_form
from ouroboros import dialogue_store as ds, owner_words as ow
from ouroboros.chat_chain import format_address, row_address
from ouroboros.project_dialogue import build_owner_message_ref

ROOT = "root0001"
TS = "2026-09-30T05:41:45+00:00"
TARGET = {"address": "row:1@2026-09-30T05:40:00+00:00#0123456789ab", "author": "Ouroboros",
          "text": "The proposed plan, step by step."}


def _stored(tmp_path, text, client_id, *, ts=TS):
    ds.append(tmp_path, "chat", {"ts": ts, "direction": "in", "chat_id": 1, "text": text,
                                 "client_message_id": client_id, "task_id": ""})
    return next(entry.row for entry in ds.iter_probes(tmp_path, "chat", [("client_message_id", client_id)]))


def _root_holding(tmp_path, origin, held):
    ref = build_owner_message_ref(chat_id=1, client_message_id=origin["client_message_id"], ts=origin["ts"],
                                  text=origin["text"])
    return {"id": ROOT, "metadata": {"origin_message_ref": ref},
            "held_owner_messages": {format_address(row_address(row)): row for row in held}}


def test_a_message_its_root_holds_and_names_as_its_origin_is_one_row(tmp_path):
    """Opus F1 E1: the page writer read the origin's row and the held copy of it under two references, the second
    stamped as a mailbox delivery that never happened."""
    words = "Please rebuild the index and tell me what changed."
    origin = _stored(tmp_path, words, "msg-o")
    rows, absent = ow.task_owner_words(tmp_path, ROOT, task=_root_holding(tmp_path, origin, [origin]))
    assert [(row["source"], row["ref"], row["text"]) for row in rows] == [("origin_message", "chat 1 / msg-o", words)]
    assert absent == ""


@pytest.mark.parametrize("carrier", ["origin_ref", "origin_text", "binding", "corpus"])
@pytest.mark.parametrize("source_state", ["readable", "missing", "error"])
def test_legacy_origin_and_held_copy_share_identity_without_collapsing_another_message(tmp_path, monkeypatch, carrier, source_state):
    from ouroboros.owner_relay import held_owner_messages, retain_owner_message
    from tests.test_owner_relay import context

    for ts in (TS, "2026-09-30T05:42:00+00:00"):
        ds.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "ts": ts, "text": "yes"})
    origin, other = [item.row for item in ds.iter_rows(tmp_path, "chat")]
    ref = build_owner_message_ref(chat_id=1, client_message_id="", ts=TS, text="yes")
    ctx = context(tmp_path); ctx.task_metadata = {"origin_message_ref": ref}
    held_owner_messages(ctx)
    retain_owner_message(ctx, other)
    if source_state != "readable":
        def unavailable(*_args):
            if source_state == "error":
                raise OSError("source unavailable")
            return None
        monkeypatch.setattr("ouroboros.project_dialogue.resolve_owner_message_source", unavailable)
    record = {"id": ROOT, "held_owner_messages": ctx._held_owner_messages}
    if carrier == "binding":
        save_bindings(tmp_path, {"bindings": {ROOT: {"task_id": ROOT, "project_id": "alpha", "project_chat_id": 101,
                                                     "source_text": "yes", "source_ref": ref}}})
    else:
        record["metadata"] = {"origin_message_ref": ref}
        if carrier == "origin_text":
            record["metadata"]["origin_message_text"] = "yes"
        elif carrier == "corpus":
            record["metadata"]["owner_corpus"] = [{"source": "origin_message", "content": "yes"}]
    rows, absent = ow.task_owner_words(tmp_path, ROOT, task=record)
    assert not absent
    assert [(r["ref"], r["text"]) for r in rows] == [(format_address(row_address(origin)), "yes"),
                                                     (format_address(row_address(other)), "yes")]


@pytest.mark.parametrize("author", ["door", "task", "continuation"])
def test_a_legacy_origin_quoted_back_into_the_live_turn_is_one_known_source(tmp_path, author):
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import inject_relay, owner_quote, relay_envelope
    from tests.test_owner_relay import context

    row = {"chat_id": 1, "direction": "in", "ts": TS, "text": "yes"}
    ds.append(tmp_path, "chat", row)
    stored = next(item.row for item in ds.iter_rows(tmp_path, "chat"))
    ctx = context(tmp_path)
    ctx.task_metadata = {"origin_message_ref": build_owner_message_ref(chat_id=1, client_message_id="", ts=TS, text="yes"),
                         "origin_message_text": "yes"}
    if author != "door":
        ctx.task_metadata.update(objective_author={"kind": author}, owner_corpus=[
            {"source": "origin_message", "content": "yes"},
            {"source": "origin_message", "content": "yes", "chat_id": "1", "client_message_id": "another"}])
    _initialize_owner_directives(ctx, [{"role": "user", "content": "yes"}])
    inject_relay(ctx, {"relay": relay_envelope("same", [owner_quote(tmp_path, stored)], chat_id=1),
                       "owner_rows": [stored], "text": "context", "source_task_id": "other"}, [])
    expected = ["yes"] if author == "door" else ["yes", "yes"]
    assert [r["text"] for r in ow.directive_owner_rows(ctx)] == expected
    assert [r["text"] for r in ow.governing_words_for_schedule(ctx)[ow.FIELD]] == expected


def test_missing_origin_identity_does_not_infer_a_match_from_equal_words(tmp_path):
    first = _stored(tmp_path, "yes", "one")
    second = _stored(tmp_path, "yes", "two", ts="2026-09-30T05:42:00+00:00")
    rows, _ = ow.task_owner_words(tmp_path, ROOT, task={"origin_message_text": "yes",
        "held_owner_messages": {format_address(row_address(r)): r for r in (first, second)}})
    assert {r["ref"] for r in rows} >= {"chat 1 / one", "chat 1 / two"}
    assert len(rows) == 3, "without an origin reference, two possible identical sources cannot be guessed into one"


def test_two_messages_with_the_same_words_stay_two_rows(tmp_path):
    origin = _stored(tmp_path, "yes", "msg-a")
    other = _stored(tmp_path, "yes", "msg-b", ts="2026-09-30T05:42:00+00:00")
    rows, _absent = ow.task_owner_words(tmp_path, ROOT, task=_root_holding(tmp_path, origin, [origin, other]))
    assert [(row["source"], row["ref"]) for row in rows] == [("origin_message", "chat 1 / msg-a"),
                                                             ("owner_mailbox", "chat 1 / msg-b")]


def test_the_page_writer_reads_the_words_a_follow_up_carries(tmp_path):
    corpus = [{"source": "owner_mailbox", "content": "Check staging every Monday.", "msg_id": "m1", "reply_to": TARGET},
              {"source": "initial_text", "content": "a work order, not my human's words"}]
    record = {"id": "followup-root", "metadata": {"objective_author": {"kind": "task", "task_id": "creator"},
                                                  "owner_corpus": corpus}}
    rows, absent = ow.task_owner_words(tmp_path, "followup-root", task=record)
    assert [(row["source"], row["text"]) for row in rows] == [("owner_mailbox", "Check staging every Monday."),
                                                              (ow.REPLY_TARGET, TARGET["text"])]
    assert absent == "" and rows[1]["author"] == "Ouroboros"
    bare, marker = ow.task_owner_words(tmp_path, "followup-root", task={"id": "followup-root", "metadata": {}})
    assert bare == [] and marker == ow.NOT_RECORDED, "without a carried corpus the absence is still named"


def test_the_by_reference_form_keeps_each_rows_own_author(tmp_path, monkeypatch):
    from ouroboros import memory_fallback

    rows = [ow._row("Do the migration tonight.", source="origin_message", carrier="origin_message", task_id="t1",
                    ts=TS, ref="chat 1 / msg-o"),
            ow._row("", source=ow.REPLY_TARGET, carrier="ctx", task_id="t1", ref=TARGET["address"], author="Sasha")]
    monkeypatch.setattr(ow, "task_owner_words", lambda root, task: (rows, ""))
    item = memory_fallback._Row(({}, {"root_task_id": "t1"}, 0), "t1", "a line", "")
    _group, whole, pointer = memory_fallback._owner_words(tmp_path, [item])["t1"]
    mine, target = pointer.splitlines()[1:]
    assert mine.startswith(f"[{TS} · owner · origin_message of task t1 · chat 1 / msg-o] (25 chars")
    assert target == (f"[Sasha: the message my human replied to, not my human's words · {TARGET['address']}] "
                      f"{ow.UNREAD_TARGET}"), "a reply target is never signed as my human"
    assert "· owner ·" not in target and whole.count(ow.words_stamp(rows[1])) == 1, "one stamp in both forms"


def test_one_place_snapshot_serves_a_whole_read(tmp_path, monkeypatch):
    from ouroboros import places
    from tests.test_place_owner_author import _place_row

    connected = places.connect_place(tmp_path, connector="bridge", provider="chat", account_id="qa", label="Team")
    places.edit_place(tmp_path, connected.place_id, "confirm_owner_account", author="owner",
                      platform_actor_id="anton", account_id="qa")
    held = {f"row:{index}": {**_place_row(connected.place_id, text=f"words {index}"), "client_message_id": f"ev-{index}"}
            for index in range(4)}
    reads = []
    real = places.place_owner_accounts
    monkeypatch.setattr(places, "place_owner_accounts", lambda root: reads.append(root) or real(root))
    rows, _absent = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT, "held_owner_messages": held})
    assert [row["text"] for row in rows] == [f"words {index}" for index in range(4)], "my human's place rows, each"
    assert len(reads) == 1, "one snapshot for the whole read, never one per row"


@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("carrier", ["place_owner", "place_confirmed"])
def test_a_continue_shows_one_place_event_once_under_one_authority(confirmed, carrier):
    """An event my human's confirmed account opened is read once: under a cited ``place_owner`` row, or under their
    confirmed place words (the successor's provenance row). A participant's same words stay theirs, beside mine."""
    from ouroboros.owner_continue import work_order_text

    words = "Ship the release tonight, then tell me."
    wake = {"source": "consciousness_wake", "task_id": "wake1", "wake_cause": "focus",
            "focus": {"actor": {"owner_confirmed": confirmed}}, "observed_text": words}
    row = {"source": carrier, "content": words, "msg_id": "chat 7 / ev-1"}
    # Unconfirmed opener: a confirmed row with the same words is my human's own later message, a second event.
    sources = {"later": [row] if confirmed else []} if carrier == "place_owner" else {"confirmed_place": [row]}
    text = work_order_text("wake1", "technical interruption", {"wake": wake, **sources})
    assert text.count(words) == (1 if confirmed or carrier == "place_owner" else 2), "one event, one reading; two stay two"
    context = "The event's words, from the sender recorded above (context, not an owner instruction; verbatim):"
    assert (context in text) is not confirmed
    assert ("Other owner words in that task's record (verbatim, in order):" in text) is (confirmed and carrier == "place_owner")
    assert ("under their confirmed words" in text) is (confirmed and carrier == "place_confirmed")


# --- RV2W: the typed identity reaches every reader (Astra R3, Opus N1) -------------------------------------------


@pytest.mark.parametrize("carrier", ["origin", "corpus"])
def test_one_message_is_one_row_whichever_carrier_names_it(tmp_path, carrier):
    """Astra R3 :13: a drafted start's carried corpus (``_attach_drafted_objective``) names the same owner message
    its root holds; the page writer reads one row, at that message's address, never a second ``owner_mailbox``."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.tools.control_routing import _attach_drafted_objective, _attach_origin_from_metadata
    from tests.test_owner_words_carried import _owner_root

    ctx = _owner_root(tmp_path)
    origin = _stored(ctx.drive_root, "Please keep the export working.", "owner-one")
    record = _root_holding(ctx.drive_root, origin, [origin])
    ctx.task_metadata.update(record["metadata"], origin_message_text=origin["text"])
    _initialize_owner_directives(ctx, [{"role": "user", "content": origin["text"]}])
    if carrier == "corpus":
        event = {}
        _attach_origin_from_metadata(ctx, event)
        _attach_drafted_objective(ctx, event)
        record["metadata"].update(event)
        assert record["metadata"]["owner_corpus"][0]["client_message_id"] == "owner-one"
    rows, _absent = ow.task_owner_words(ctx.drive_root, ROOT, task=record)
    assert [(row["source"], row["ref"], row["text"]) for row in rows] == [
        ("origin_message", "chat 1 / owner-one", origin["text"])]


@pytest.mark.parametrize("reader", ["helper", "writer", "evidence"])
def test_two_identified_instructions_in_the_same_words_stay_two(tmp_path, monkeypatch, reader):
    """Two owner turns approve different assignments with the same "Yes." Each reader can tell which is current."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules
    from tests.test_owner_words_carried import _owner_root
    from tests.test_schedule_edit_words import _own_install

    root = _owner_root(tmp_path).drive_root
    _own_install(monkeypatch, root)

    def turn(client_id, ts):
        row = _stored(root, "Yes.", client_id, ts=ts)
        ref = build_owner_message_ref(chat_id=1, client_message_id=client_id, ts=ts, text=row["text"])
        ctx = _owner_root(tmp_path, {"origin_message_ref": ref, "origin_message_text": row["text"]})
        ctx.current_chat_id = 1
        _initialize_owner_directives(ctx, [{"role": "user", "content": row["text"]}])
        return ctx, row

    first, first_row = turn("first-yes", TS)
    assert _handle_schedule_followup(first, relation="independent", objective="Check staging.",
                                     owner_words="Yes.", cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [registered] = schedules.list_scheduled_tasks(root)["tasks"]
    second, _ = turn("second-yes", "2026-09-30T05:42:00+00:00")
    assert json.loads(_manage_schedules(second, action="update", schedule_id=registered["id"],
                                       objective="Check the report.", reason="Owner approved the change.",
                                       owner_words="Yes."))["ok"]
    [updated] = schedules.list_scheduled_tasks(root)["tasks"]
    [prior] = updated["prior_owner_corpus"]
    assert (prior["client_message_id"], prior["content"]) == ("first-yes", "Yes.")
    successor = schedules._task_from_schedule(updated)
    assert [row["client_message_id"] for row in successor["metadata"]["owner_corpus"]] == ["second-yes"]
    run_id = successor["id"]
    live = SimpleNamespace(task_id=run_id, task_metadata=successor["metadata"])
    _initialize_owner_directives(live, [{"role": "user", "content": successor["text"]}])
    if reader == "helper":
        packet = ow.governing_words_for_schedule(live)
        words, history = packet[ow.FIELD], packet[ow.SCHEDULE_FIELD]
    elif reader == "evidence":
        rows = _accept_owner_directives(live, None, run_id)
        words = [{"text": row["content"], "ref": f"chat 1 / {row['client_message_id']}"}
                 for row in rows if row.get("source") in ow.OWNER_WORD_SOURCES]
        history = [row for row in rows if row.get("source") == ow.SCHEDULE_TEXT]
    else:
        words = ow.task_owner_words(root, run_id, task=successor)[0]
        history = ow.task_schedule_items(successor)
        current_text = ow.render_owner_words(words, audience="writer")
        prior_text = ow.render_schedule_text(history, audience="writer")
        assert "second-yes" in current_text and "first-yes" not in current_text
        assert "earlier consent does not authorize the current text" in prior_text
    [active] = words
    assert active["text"] == "Yes." and "second-yes" in active["ref"]
    [earlier] = [row["content"] for row in history if row.get("supplier") == ow.PRIOR_ASSIGNMENT_SOURCE]
    assert ("chat 1 / first-yes" in earlier or format_address(row_address(first_row)) in earlier)
    assert "Yes." in earlier and "earlier consent does not authorize the current text" in earlier
    assert "second-yes" not in earlier


def test_rows_without_any_id_still_repeat_only_by_their_words():
    """The other side of the identity rule: rows that name no id at all keep the earlier dedup by their words."""
    from ouroboros.review_evidence_sections import _accept_owner_directives

    ctx = SimpleNamespace(task_id="run", _owner_directives=[
        {"source": "owner_mailbox", "content": "Yes."}, {"source": "owner_mailbox", "content": "Yes."},
        {"source": "owner_mailbox", "content": "Yes.", "msg_id": "m-1"}])
    assert [row.get("msg_id") for row in _accept_owner_directives(ctx, None, "run")] == [None, "m-1"]


def test_legacy_held_rows_without_client_ids_keep_their_canonical_handles(tmp_path):
    """Legacy held rows have no client id, so their retained row addresses must remain distinct."""
    held = {
        "row:1@2026-09-30T05:40:00+00:00#aaaaaaaaaaaa": {
            "direction": "in", "chat_id": 1, "text": "first legacy instruction",
            "ts": "2026-09-30T05:40:00+00:00"
        },
        "row:1@2026-09-30T05:41:00+00:00#bbbbbbbbbbbb": {
            "direction": "in", "chat_id": 1, "text": "second legacy instruction",
            "ts": "2026-09-30T05:41:00+00:00"
        },
    }
    rows, absent = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT, "held_owner_messages": held})
    assert absent == ""
    assert [(row["text"], row["ref"]) for row in rows] == [
        ("first legacy instruction", next(iter(held))),
        ("second legacy instruction", list(held)[1]),
    ]


@pytest.mark.parametrize("carrier", ["origin_text", "origin_ref", "binding", "annotation", "held", "mailbox"])
@pytest.mark.parametrize("target_kind", ["message", "task_card"])
def test_fallback_carriers_keep_the_whole_reply_target(tmp_path, monkeypatch, carrier, target_kind):
    """The same stored reply reaches the page writer through each supported fallback, not only its live corpus."""
    from ouroboros.chat_references import reference_from_row
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.project_dialogue import append_chat_annotation

    proposal = {"chat_id": 1, "direction": "out", "ts": "2026-09-30T05:40:00Z",
                "text": "A whole proposal. " * 100, "client_message_id": "proposal"}
    ds.append(tmp_path, "chat", proposal)
    reference = (reference_from_row(proposal) if target_kind == "message"
                 else {"address": "task:some-work", "snippet": "A work card, not a message."})
    owner = {"chat_id": 1, "direction": "in", "ts": TS, "text": "Yes, do that.",
             "client_message_id": "reply", "reply_to": reference}
    ds.append(tmp_path, "chat", owner)
    stored = next(item.row for item in ds.rows_by_client_id(tmp_path, "reply"))
    ref = build_owner_message_ref(chat_id=1, client_message_id="reply", ts=TS, text=owner["text"])
    record = {"id": ROOT}
    if carrier.startswith("origin"):
        record["origin_message_ref"] = ref
        if carrier == "origin_text":
            record["origin_message_text"] = owner["text"]
    elif carrier == "binding":
        save_bindings(tmp_path, {"bindings": {ROOT: {"task_id": ROOT, "project_id": "alpha", "project_chat_id": 101,
                                                     "source_text": owner["text"], "source_ref": ref}}})
    elif carrier == "annotation":
        append_chat_annotation(tmp_path, "reply", action="steer_task", target=ROOT, status="read", routing_token="r")
    elif carrier == "held":
        record["held_owner_messages"] = {format_address(row_address(stored)): stored}
    else:
        write_relay(tmp_path, ROOT, relay_id="pending", note="context", quotes=[owner_quote(tmp_path, stored)],
                    chat_id=1, teller_task_id="teller", canonical_root=tmp_path)
    rows, absent = ow.task_owner_words(tmp_path, ROOT, task=record)
    assert not absent and [row["text"] for row in rows if row["source"] != ow.REPLY_TARGET] == [owner["text"]]
    if target_kind == "task_card":
        assert not [row for row in rows if row["source"] == ow.REPLY_TARGET], "a task card is not someone's words"
        return
    [target] = [row for row in rows if row["source"] == ow.REPLY_TARGET]
    assert target["text"] == proposal["text"] and target["author"] != "owner"


@pytest.mark.parametrize("carrier", ["origin_message", "binding"])
def test_retained_owner_text_survives_unreadable_reply_source(tmp_path, monkeypatch, carrier):
    def unavailable(*_args, **_kw):
        raise OSError("source temporarily unreadable")
    monkeypatch.setattr("ouroboros.project_dialogue.resolve_owner_message_source", unavailable)
    rows = ow._message_rows(tmp_path, ROOT, "Exact retained owner words", {"chat_id": 1,
                            "client_message_id": "original"}, carrier)
    assert [r["text"] for r in rows] == ["Exact retained owner words"]


def _drafted_corpus(tmp_path, stored):
    from ouroboros.tools.tool_context import ToolContext

    ref = build_owner_message_ref(chat_id=1, client_message_id=stored["client_message_id"], ts=stored["ts"],
                                  text=stored["text"])
    main = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="main0001", current_task_type="task",
                       task_metadata={"origin_message_ref": ref, "origin_message_text": stored["text"]})
    main._owner_directives = [{"source": "initial_user", "content": stored["text"]}]
    return ref, ow.carried_owner_corpus(main, stored["text"])  # tools/control_routing._attach_drafted_objective


@pytest.mark.parametrize("successor", ["drafted", "continue"])
def test_a_drafted_start_and_a_continue_successor_read_their_origin_once(tmp_path, successor):
    """Opus N1 (E3, E4): the corpus row of the origin stands at the record's own origin address and time, so the
    copy the root's context holds (``owner_relay.held_owner_messages``) is the same row, not a false mailbox one."""
    from ouroboros.owner_continue import owner_corpus_rows
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.tools.tool_context import ToolContext

    words = "Please rebuild the index and tell me what changed."
    stored = _stored(tmp_path, words, "msg-o")
    ref, corpus = _drafted_corpus(tmp_path, stored)
    if successor == "continue":
        corpus = owner_corpus_rows({"original": {"source": "origin_message", "content": words, "origin_message_ref": ref},
                                    "later": []})
    author = {"kind": "task" if successor == "drafted" else "continuation", "task_id": "main0001"}
    metadata = {"origin_message_ref": ref, "origin_message_text": words, "objective_author": author,
                "owner_corpus": corpus}
    worker = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root2", task_metadata=metadata,
                         current_task_type="task")
    record = {"id": "root2", "metadata": metadata, "held_owner_messages": dict(held_owner_messages(worker))}
    assert record["held_owner_messages"], "the root's context holds its origin row"
    rows, _absent = ow.task_owner_words(tmp_path, "root2", task=record)
    assert [(row["source"], row["ref"], row["ts"]) for row in rows] == [("origin_message", "chat 1 / msg-o", stored["ts"])]


def test_a_selected_source_and_the_door_keep_their_own_identities_for_two_generations(tmp_path):
    """``start_task(owner_source=...)``: the selected message opens the start under its own room, client id and time,
    the run's own door message stays beside it under its own, and another held message keeps its own, in the carried
    corpus and in the start record's every reader. A second start from that work selects a third message: each of the
    three keeps its identity there too, none takes the record's origin stamp (``_corpus_carrier``)."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.tools.tool_context import ToolContext
    from tests.test_safety_focus_bundle import ORIGIN_AUTHOR, _sources

    a = _stored(tmp_path, "Draw a diagram of the garden beds", "msg-a", ts="2024-04-08T13:20:00+00:00")
    b = _stored(tmp_path, "Check the totals in the seed table", "msg-b", ts="2024-04-08T13:45:00+00:00")
    c = _stored(tmp_path, "1. Use blue and gold", "msg-c", ts="2024-04-09T10:14:00+00:00")
    ref_a, _words = owner_row_source(a)
    main = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="main0001", current_task_type="task",
                       task_metadata={"origin_message_ref": ref_a, "origin_message_text": a["text"]})
    main._owner_directives = [{"source": "initial_user", "content": a["text"]},
                              {"source": "owner_mailbox", "content": b["text"], "msg_id": "mail-b",
                               "client_message_id": "msg-b", "chat_id": "1", "ts": b["ts"]}]
    ref_b, words_b = owner_row_source(b)
    corpus = ow.carried_owner_corpus(main, words_b, source=b)
    identity = [(row["source"], row.get("client_message_id"), row.get("ts"), row["content"]) for row in corpus]
    assert identity == [("origin_message", "msg-b", b["ts"], b["text"]), ("origin_message", "msg-a", a["ts"], a["text"])]
    assert main._owner_directives[0] == {"source": "initial_user", "content": a["text"]}, "the run's own corpus stays"
    assert ow.carried_owner_corpus(main, a["text"]) == [  # without a selection the door opens the start as before
        {"client_message_id": "msg-a", "chat_id": "1", "ts": a["ts"], "row_sha256": ref_a["row_sha256"],
         "source": "origin_message", "content": a["text"]},
        {k: v for k, v in main._owner_directives[1].items()}]
    assert [row.get("client_message_id") for row in ow.carried_owner_corpus(main, a["text"], source=a)] == [
        "msg-a", "msg-b"], "normalize the door before deduplication, even when selecting that same opening"

    first = {"id": "gen1", "origin_message_ref": ref_b, "origin_message_text": words_b,
             "metadata": {"objective_author": {"kind": "task", "task_id": "main0001"}, "owner_corpus": corpus}}
    rows, _absent = ow.task_owner_words(tmp_path, "gen1", task=first)
    assert [(row["ref"], row["ts"], row["text"]) for row in rows] == [
        ("chat 1 / msg-b", b["ts"], b["text"]), ("chat 1 / msg-a", a["ts"], a["text"])]
    worker = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="gen1", current_task_type="task",
                         task_metadata={**first["metadata"], "origin_message_ref": ref_b, "origin_message_text": words_b})
    _initialize_owner_directives(worker, [{"role": "user", "content": "Check the seed table totals"}])
    assert [(row["ref"], row["text"]) for row in ow.directive_owner_rows(worker)] == [
        ("chat 1 / msg-b", b["text"]), ("chat 1 / msg-a", a["text"])]
    # Both messages are retained origins. Their labels cannot say that both opened the run that reads them.
    assert _sources(worker)["occasion"]["sources"] == [
        {"source": "origin_message", "content": row["text"], "carried": True, "author": ORIGIN_AUTHOR,
         "chat_id": "1", "client_message_id": row["client_message_id"], "ts": row["ts"]} for row in (b, a)]
    inherited = ow.carried_owner_corpus(worker, words_b)
    assert [(row.get("client_message_id"), row["ts"], row["content"]) for row in inherited] == [
        ("msg-b", b["ts"], words_b), ("msg-a", a["ts"], a["text"])]

    ref_c, words_c = owner_row_source(c)
    second_corpus = ow.carried_owner_corpus(worker, words_c, source=c)
    assert [(row.get("client_message_id"), row["content"]) for row in second_corpus] == [
        ("msg-c", c["text"]), ("msg-b", b["text"]), ("msg-a", a["text"])]
    second = {"id": "gen2", "origin_message_ref": ref_c, "origin_message_text": words_c,
              "metadata": {"objective_author": {"kind": "task", "task_id": "gen1"}, "owner_corpus": second_corpus}}
    rows, _absent = ow.task_owner_words(tmp_path, "gen2", task=second)
    assert [(row["ref"], row["ts"], row["text"]) for row in rows] == [
        ("chat 1 / msg-c", c["ts"], c["text"]), ("chat 1 / msg-b", b["ts"], b["text"]),
        ("chat 1 / msg-a", a["ts"], a["text"])]


@pytest.mark.parametrize("carrier", ["verified-answer", "legacy-reading-only", "bound-snapshot-only",
                                     "rival-binding", "rival-detail", "rebuilt-row", "missing-kind"])
def test_a_selected_late_quiz_comment_keeps_only_proven_mail_kind(tmp_path, monkeypatch, carrier):
    """Selection and Continue keep the bound question and comment; only an attested kind supplies a Safety cite."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_mailbox import KIND_OWNER_TEXT
    from ouroboros.owner_relay import held_owner_messages, owner_row_address, owner_row_source, retain_owner_message
    from ouroboros.safety_evidence import locate_safety_quote
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control_routing
    from ouroboros.tools.tool_context import ToolContext
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted
    from tests.test_safety_focus_bundle import _sources

    has_snapshot = carrier != "legacy-reading-only"
    asker, quiz = "chart-asker", "legend-choice"
    comment, detail = "Wait until the labels are checked.", "For the printout only."
    card = {"quiz_id": quiz, "question": "Which legend should the chart use?", "options": ["Blue and gold"],
            "option_details": [detail], "answered_index": 0, "comment": comment, "state": "answered",
            "answered_at": "2026-09-30T05:42:00+00:00", "answered_after_terminal": True}
    late = {"task_id": asker, "quiz_id": quiz}
    if has_snapshot:
        late["answer_snapshot"] = {"task_id": asker, "quiz": card}
    origin = _stored(tmp_path, "Compare the two charts.", "opening")
    row = ds.append(tmp_path, "chat", {"direction": "in", "source": "web", "chat_id": 1, "text": comment,
                                      "client_message_id": f"quiz_late_answer:{asker}:{quiz}", "late_answer": late,
                                      "ts": "2026-09-30T05:42:03+00:00"}).row
    ref, _ = owner_row_source(row)
    origin_ref, origin_words = owner_row_source(origin)
    teller = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="teller", current_task_type="task",
                         task_metadata={"origin_message_ref": origin_ref, "origin_message_text": origin_words})
    teller.current_chat_id = 1
    assert retain_owner_message(teller, row) is not None
    if not has_snapshot:
        # The old reader retained its exact answer reading by value. Its quiz is now unreadable; the old
        # corpus still supplies the question and comment, but it never recorded the delivery kind.
        teller._owner_directives = [{"source": "owner_mailbox", "content": comment, "row_sha256": ref["row_sha256"],
                                     "quiz_id": quiz, "source_task_id": asker, "reply_to": ow.answered_card_reply(card, asker)}]

    emitted = []
    monkeypatch.setattr(control_routing, "send_act",
                        lambda _ctx, event, **_kw: emitted.append(event) or {"status": "queued"})
    monkeypatch.setattr(control_routing, "_promotion_pool_disabled_from_snapshot", lambda _ctx: "")
    assert control_routing._start_task(teller, "Check the chart legend", title="Legend", workspace="none",
                                       owner_source=owner_row_address(row)).startswith("Queued to start: separate task")
    [event] = emitted
    assert event["source_ref"] == ref
    receiver = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=event["task_id"], current_task_type="task",
                           task_metadata={"origin_message_ref": event["source_ref"], "origin_message_text": event["source_text"],
                                          "origin_message_snapshot": event["origin_message_snapshot"],
                                          "owner_corpus": event["owner_corpus"], "objective_author": event["objective_author"]})
    _initialize_owner_directives(receiver, [{"role": "user", "content": event["objective"]}])
    assert owner_row_address(row) in held_owner_messages(receiver, defer_persist=True)
    bundle = _sources(receiver)
    [reading] = [item for item in bundle["occasion"]["sources"] if item.get("content") == comment]
    assert reading["source"] == "owner_mailbox" and reading["ts"] == row["ts"] and reading["carried"] is True
    assert reading["reply_to"]["address"] == f"quiz {quiz} of task {asker}"
    assert reading.get("mail_kind") == (KIND_OWNER_TEXT if has_snapshot else None)
    assert locate_safety_quote(comment, bundle)["kind"] == ("owner" if has_snapshot else "unconfirmed")
    assert locate_safety_quote(detail, bundle)["kind"] == "quoted_context"

    # The receiving store may hold the start's snapshots by value but not the original chat or asking task.
    drive = tmp_path / "successor-store" if carrier == "bound-snapshot-only" else tmp_path
    drive.mkdir(exist_ok=True)
    _, _, workers = _install_queue(drive, monkeypatch)
    predecessor = receiver.task_id
    metadata, held = dict(receiver.task_metadata), {}
    kind = reading.get("mail_kind")
    if carrier.startswith("rival-"):
        selected, *rest = metadata["owner_corpus"]
        bad = ({"quiz_id": "other-legend", "reply_to": {**selected["reply_to"],
                                                        "address": f"quiz other-legend of task {asker}"}}
               if carrier == "rival-binding" else
               {"reply_to": {**selected["reply_to"], "text": selected["reply_to"]["text"].replace(detail, "For every copy.")}})
        metadata["owner_corpus"] = [{**selected, **bad}, *rest]
        kind = None
    elif carrier == "rebuilt-row":
        held[owner_row_address(row)] = {**row, "_owner_corpus_rebuilt": True}
        kind = None
    elif carrier == "missing-kind":
        selected, *rest = metadata["owner_corpus"]
        metadata["owner_corpus"] = [{k: v for k, v in selected.items() if k != "mail_kind"}, *rest]
        kind = None
    _interrupted(drive, predecessor, chat_id=1, metadata=metadata, origin_message_ref=ref,
                 origin_message_text=comment, owner_mailbox={"read_complete": True, "rows": []}, held_owner_messages=held)
    for nonce in (NONCE, "press-0002-abcdef"):
        ack = admit_continuation(predecessor, action_nonce=nonce)
        assert ack.get("ok"), ack
        [successor] = workers.PENDING
        assert successor["text"].count(comment) == 1
        assert successor["text"].count(card["question"]) == 1 and successor["text"].count(detail) == 1
        ctx = ToolContext(repo_dir=tmp_path, drive_root=drive, task_id=successor["id"], current_task_type="task",
                          task_metadata=successor["metadata"])
        _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
        [seeded] = [item for item in ctx._owner_directives if item.get("row_sha256") == ref["row_sha256"]]
        assert seeded["source"] == "owner_mailbox" and seeded["content"] == comment
        assert seeded["reply_to"] == reading["reply_to"]
        continued = _sources(ctx)
        [seen] = [item for item in continued["occasion"]["sources"] if item.get("content") == comment]
        assert seen["reply_to"] == reading["reply_to"] and seen["ts"] == row["ts"]
        assert seen.get("mail_kind") == kind
        assert locate_safety_quote(comment, continued)["kind"] == ("owner" if kind else "unconfirmed")
        assert locate_safety_quote(detail, continued)["kind"] == "quoted_context"
        if carrier in {"verified-answer", "rival-binding", "rival-detail", "missing-kind"}:
            ctx.current_chat_id = 1
            emitted.clear()
            assert control_routing._start_task(ctx, "Check the printed legend", title="Print", workspace="none").startswith("Queued to start: separate task")
            [inherited] = emitted
            assert inherited["source_ref"] == ref
            first = inherited["owner_corpus"][0]
            assert (first["row_sha256"], first["content"], first["reply_to"]) == (ref["row_sha256"], comment, reading["reply_to"])
            assert first.get("mail_kind") == kind
        predecessor = successor["id"]
        workers.PENDING.clear()
        write_task_result(drive, predecessor, "cancelled", result="interrupted",
                          cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"},
                          owner_mailbox={"read_complete": True, "rows": []})


@pytest.mark.parametrize("legacy", [False, True], ids=["named", "legacy"])
@pytest.mark.parametrize("door", ["turn_id", "no_identity"])
def test_a_suppressed_first_message_keeps_its_words_and_never_takes_the_selected_identity(tmp_path, door, legacy):
    """My human's first message never logged (``origin_suppressed``): an owner turn still has the id its door stamped
    on the turn (``turn_id``); a root a direct repair request started has none at all (``no_identity``, the
    ``/api/command`` door without a control). The run selects B: the first message's words ride beside B under that
    turn id, or with no identity, never under B's, and the new work reads them as their own message, not its opening."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.tools.tool_context import ToolContext

    first = "Draw the garden diagram without logging this"
    b = _stored(tmp_path, "Check the totals in the seed table", "msg-b", ts="2024-04-08T13:45:00+00:00")
    if legacy:
        b = ds.append(tmp_path, "chat", {"direction": "in", "chat_id": 1, "text": first,
                                       "ts": "2024-04-08T13:47:00+00:00"}).row
    metadata = {"origin_suppressed": True, **({"client_message_id": "turn-a"} if door == "turn_id" else {})}
    main = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="main0001", current_task_type="task",
                       task_metadata=metadata)
    main.current_chat_id = 1
    main._owner_directives = [{"source": "initial_user", "content": first}]
    ref_b, words_b = owner_row_source(b)
    corpus = ow.carried_owner_corpus(main, words_b, source=b)
    carried = {"turn_id": {"client_message_id": "turn-a", "chat_id": "1", "source": "origin_message", "content": first},
               "no_identity": {"source": "initial_user", "carried": True, "content": first}}[door]
    selected_ids = {"msg_id": format_address(row_address(b))} if legacy else {"client_message_id": "msg-b"}
    selected_ref = format_address(row_address(b)) if legacy else "chat 1 / msg-b"
    assert corpus == [{**selected_ids, "chat_id": "1", "ts": b["ts"], "row_sha256": ref_b["row_sha256"], "source": "origin_message",
                       "content": b["text"]}, carried]
    record = {"id": "gen1", "origin_message_ref": ref_b, "origin_message_text": words_b,
              "metadata": {"objective_author": {"kind": "task", "task_id": "main0001"}, "owner_corpus": corpus}}
    rows, _absent = ow.task_owner_words(tmp_path, "gen1", task=record)
    first_ref = "chat 1 / turn-a" if door == "turn_id" else ""
    assert [(row["ref"], row["text"]) for row in rows] == [(selected_ref, b["text"]), (first_ref, first)]
    worker = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="gen1", current_task_type="task",
                         task_metadata={**record["metadata"], "origin_message_ref": ref_b, "origin_message_text": words_b})
    _initialize_owner_directives(worker, [{"role": "user", "content": "Check the seed table totals"}])
    assert [(row["ref"], row["text"]) for row in ow.directive_owner_rows(worker)] == [
        (selected_ref, b["text"]), (first_ref, first)], "never under B's identity, never in B's words"


@pytest.mark.parametrize("legacy", [False, True], ids=["addressed", "legacy"])
def test_a_continue_successor_that_selects_another_message_keeps_its_original_under_its_own_identity(tmp_path, legacy):
    """A Continue successor reads its original as its own opening. The current corpus stamps it; a legacy corpus
    needs its opening reference to supply the ids. Starting separate work on C never gives the original C's ids."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows
    from ouroboros.owner_relay import held_owner_messages, owner_row_source
    from ouroboros.tools.tool_context import ToolContext

    b = _stored(tmp_path, "Check the totals in the seed table", "msg-b", ts="2024-04-08T13:45:00+00:00")
    c = _stored(tmp_path, "1. Use blue and gold", "msg-c", ts="2024-04-09T10:14:00+00:00")
    ref_b, words_b = owner_row_source(b)
    original = {"source": "origin_message", "content": words_b}
    corpus = [original] if legacy else owner_corpus_rows({"original": {**original, "origin_message_ref": ref_b}, "later": []})
    if not legacy:
        assert corpus == [{**original, "chat_id": "1", "client_message_id": "msg-b", "ts": b["ts"],
                           "row_sha256": ref_b["row_sha256"]}]
    successor = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="succ0001", current_task_type="task",
                            task_metadata={"origin_message_ref": ref_b, "origin_message_text": words_b, "owner_corpus": corpus,
                                           "objective_author": {"kind": "continuation", "predecessor_task_id": "gen1"}})
    _initialize_owner_directives(successor, [{"role": "user", "content": "[CONTINUE] ..."}])
    from ouroboros.owner_relay import retain_owner_message
    assert retain_owner_message(successor, c) and len(held_owner_messages(successor)) == 2
    ref_c, words_c = owner_row_source(c)
    started = ow.carried_owner_corpus(successor, words_c, source=c)
    assert [(row["source"], row.get("client_message_id"), row.get("ts"), row["content"]) for row in started] == [
        ("origin_message", "msg-c", c["ts"], c["text"]), ("origin_message", "msg-b", b["ts"], b["text"])]
    record = {"id": "gen2", "origin_message_ref": ref_c, "origin_message_text": words_c,
              "metadata": {"objective_author": {"kind": "task", "task_id": "succ0001"}, "owner_corpus": started}}
    rows, _absent = ow.task_owner_words(tmp_path, "gen2", task=record)
    assert [(row["ref"], row["text"]) for row in rows] == [("chat 1 / msg-c", c["text"]), ("chat 1 / msg-b", b["text"])]


def test_shared_client_id_preserves_both_files_through_selection_evidence_and_continue(tmp_path):
    """Two messages of one room share a client id and differ by their file. Each keeps its own address and its own file
    where its carrier holds it: the opening's on the door's snapshot, a relayed row's on the row the work holds (its
    corpus entry is words and physical identity, never the material), then each on the row a start that selects one of
    them carries, and in a Continue."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_relay import held_owner_messages, inject_relay, origin_snapshot, owner_row_address, owner_row_source
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from tests.test_owner_relay import context

    base = {"chat_id": 1, "client_message_id": "table", "direction": "in", "ts": TS, "text": "Table legend"}
    first, selected = [{**base, "attachments": [{"name": name, "unavailable": "missing"}]}
                       for name in ("beds.csv", "seeds.csv")]
    ctx = context(tmp_path)
    first_ref, words = owner_row_source(first)
    selected_ref, _ = owner_row_source(selected)
    ctx.task_metadata = {"origin_message_ref": first_ref, "origin_message_text": words,
                         "origin_message_snapshot": origin_snapshot(first, tmp_path)}
    _initialize_owner_directives(ctx, [{"role": "user", "content": words}])
    for row in (selected, dict(selected)):
        inject_relay(ctx, {"owner_rows": [row], "source_task_id": "table-room", "text": "Compare both files",
                           "relay": {"relay_id": "table-note"}}, [])
    expected = [first_ref["row_sha256"], selected_ref["row_sha256"]]
    addresses = [owner_row_address(row) for row in (first, selected)]
    assert [r["row_sha256"] for r in _accept_owner_directives(ctx, None, "table")] == expected
    rows = ow.directive_owner_rows(ctx)  # the corpus: two messages under their own addresses, in the words they said
    assert [(r["ref"], r["row_sha256"], r["text"]) for r in rows] == [
        (address, digest, words) for address, digest in zip(addresses, expected)]
    assert rows[0]["attachments"] == first["attachments"], "the opening's file rides its door snapshot"
    assert "attachments" not in rows[1], "a relayed row's corpus entry is its words and identity, never its material"
    assert held_owner_messages(ctx)[addresses[1]]["attachments"] == selected["attachments"], "its file rides its held row"
    assert [(r["ref"], r["attachments"]) for r in ow.governing_words_for_schedule(ctx)[ow.FIELD]] == [
        (address, row["attachments"]) for address, row in zip(addresses, (first, selected))], "a helper inherits both"
    corpus = ow.carried_owner_corpus(ctx, words, source=selected)
    assert [(r["row_sha256"], r["attachments"]) for r in corpus] == [
        (expected[1], selected["attachments"]), (expected[0], first["attachments"])]
    # An old carried opening had no address. Equal words give it neither this door's identity nor its files.
    corpus.append({"source": "origin_message", "content": words, "carried": True})
    record = {"origin_message_ref": selected_ref, "origin_message_text": words,
              "owner_mailbox": {"rows": [], "read_complete": True}, "metadata": {
                  "owner_corpus": corpus, "origin_message_snapshot": origin_snapshot(selected, tmp_path)}}
    rendered, _ = ow.task_owner_words(tmp_path, "next-table", task=record)
    assert [(r["ref"], r["text"]) for r in rendered] == [(owner_row_address(row), words) for row in (selected, first)] + [("", words)]
    restored = owner_sources(tmp_path, record, "next-table")
    assert not restored["gaps"] and restored["original"]["attachments"] == selected["attachments"]
    assert [(r.get("row_sha256"), r.get("attachments"), r["content"]) for r in restored["later"]] == [
        (expected[0], first["attachments"], words), (None, None, words)]


def test_a_worded_relay_keeps_its_file_named_when_a_different_message_opens_work(tmp_path):
    from ouroboros.chat_uploads import store_upload
    from ouroboros.main_context_authority import project_main_task_authority
    from ouroboros.owner_relay import inject_relay, owner_row_source
    from tests.test_owner_relay import context

    _, upload = store_upload(b"bed,seeds\nnorth,8\n", "beds.csv", data_dir=tmp_path)
    relayed = {"chat_id": 1, "client_message_id": "garden-file", "direction": "in", "ts": TS,
               "text": "Keep the garden table for later.", "attachments": [upload]}
    chosen = _stored(tmp_path, "Draw a new legend.", "garden-legend", ts="2026-09-30T06:00:00+00:00")
    ctx = context(tmp_path)
    inject_relay(ctx, {"owner_rows": [relayed], "source_task_id": "garden-room", "text": "Garden notes",
                       "relay": {"relay_id": "garden-note"}}, [])
    ref, words = owner_row_source(chosen)
    corpus = ow.carried_owner_corpus(ctx, words, source=chosen)
    view = project_main_task_authority({"origin_message_ref": ref, "origin_message_text": words,
                                       "metadata": {"objective_author": {"kind": "task", "task_id": ctx.task_id},
                                                    "owner_corpus": corpus}})
    [other] = view["task_owner_words"]["rows"]
    assert other["content"] == relayed["text"]
    [attachment] = other["attachments"]
    assert attachment["name"] == "beds.csv" and "not given" in attachment["staged"]
    assert "upload" not in attachment


@pytest.mark.parametrize("conflict", ["words", "files", "missing_stamp"])
def test_incomplete_seed_instruction_keeps_its_own_reply(tmp_path, conflict):
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_relay import owner_row_source
    from tests.test_owner_relay import context

    seed = _stored(tmp_path, "Count the seeds", "legend")
    ref, words = owner_row_source(seed)
    older = {"source": "origin_message", "content": words, "client_message_id": "legend", "chat_id": "1",
             "ts": TS, "carried": True, "reply_to": {"address": "garden-plan", "text": "Draw the beds"}}
    if conflict == "words":
        older["content"] = "Count the garden beds"
    elif conflict == "files":
        older["attachments"] = [{"name": "beds.csv", "unavailable": "missing"}]
    else:
        older.pop("ts")
    ctx = context(tmp_path)
    ctx._owner_directives = [older]
    corpus = ow.carried_owner_corpus(ctx, source=seed)
    opening, retained = corpus
    assert opening["row_sha256"] == ref["row_sha256"] and "reply_to" not in opening
    assert retained == older
    task = {"origin_message_ref": ref, "origin_message_text": words, "metadata": {"owner_corpus": corpus},
            "owner_mailbox": {"rows": [], "read_complete": True}}
    rows, _ = ow.task_owner_words(tmp_path, "seed-room", task=task)
    assert [r["text"] for r in rows if r["source"] != ow.REPLY_TARGET] == [words, older["content"]]
    restored = owner_sources(tmp_path, task, "seed-room")
    assert not restored["gaps"] and "reply_to" not in restored["original"]
    [carried] = restored["later"]
    assert carried["content"] == older["content"] and carried["reply_to"] == older["reply_to"]


def test_the_stored_drafted_root_reads_its_origin_once_through_the_writers_loader(tmp_path):
    """Opus N1 (E3s): the page writer's own record read (``_task_record``) of a drafted start whose context build
    persisted the held copy."""
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.tool_context import ToolContext

    words = "Please rebuild the index and tell me what changed."
    stored = _stored(tmp_path, words, "msg-o")
    ref, corpus = _drafted_corpus(tmp_path, stored)
    author = {"kind": "task", "task_id": "main0001"}
    write_task_result(tmp_path, "drafted02", "running", origin_message_ref=ref, origin_message_text=words,
                      metadata={"objective_author": author, "owner_corpus": corpus})
    held_owner_messages(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="drafted02", current_task_type="task",
                                    task_metadata={"origin_message_ref": ref, "origin_message_text": words,
                                                   "objective_author": author, "owner_corpus": corpus}))
    assert ow._task_record(tmp_path, "drafted02").get("held_owner_messages"), "the context build persisted its copy"
    rows, _absent = ow.task_owner_words(tmp_path, "drafted02")
    assert [row["text"] for row in rows] == [words] and rows[0]["ref"] == "chat 1 / msg-o"


def test_a_continue_keeps_the_opening_events_words_when_only_another_event_of_mine_says_them():
    """Opus N5: a participant's unconfirmed "Yes, go ahead." opened the wake; my human's own confirmed event later
    said the same words. Two events, two authors: the opening's words stay as context beside my human's row."""
    from ouroboros.owner_continue import work_order_text

    words = "Yes, go ahead."
    wake = {"source": "consciousness_wake", "task_id": "wake1", "wake_cause": "focus",
            "focus": {"addressed": True, "actor": {"owner_confirmed": False, "platform_actor_id": "sasha"}},
            "observed_text": words}
    later = [{"source": "place_owner", "content": words, "msg_id": "chat 7 / ev-2"}]  # another event, my human's
    text = work_order_text("wake1", "technical interruption", {"wake": wake, "later": later})
    context = "The event's words, from the sender recorded above (context, not an owner instruction; verbatim):"
    assert context in text and text.count(words) == 2, "the participant's opening words never vanish as a copy of mine"


def test_a_relay_of_several_place_rows_reads_one_place_snapshot(tmp_path, monkeypatch):
    from ouroboros import places
    from ouroboros.owner_relay import inject_relay
    from tests.test_owner_relay import context
    from tests.test_place_owner_author import _place_row

    connected = places.connect_place(tmp_path, connector="bridge", provider="chat", account_id="qa", label="Team")
    places.edit_place(tmp_path, connected.place_id, "confirm_owner_account", author="owner",
                      platform_actor_id="anton", account_id="qa")
    quoted = [{**_place_row(connected.place_id, text=f"Instruction {index}"), "client_message_id": f"owner-{index}"}
              for index in range(3)]
    reads, real = [], places.place_owner_accounts
    monkeypatch.setattr(places, "place_owner_accounts", lambda root: reads.append(root) or real(root))
    receiver = context(tmp_path)
    receiver.task_id = "receiver"
    inject_relay(receiver, {"owner_rows": quoted, "source_task_id": "teller", "text": "note", "relay": {"relay_id": "r1"}}, [])
    assert [row["content"] for row in receiver._owner_directives] == [f"Instruction {index}" for index in range(3)]
    assert len(receiver._held_owner_messages) == 3 and len(reads) == 1, "one snapshot for the whole relay"


def test_schedule_merge_scopes_reused_client_ids_by_chat():
    kept = [{"source": "owner_mailbox", "content": "one", "client_message_id": "42", "chat_id": "100"}]
    other_room = [{"source": "owner_mailbox", "content": "two", "client_message_id": "42", "chat_id": "200"}]
    same_room = [{"source": "owner_mailbox", "content": "updated", "client_message_id": "42", "chat_id": "100"}]
    assert [row["content"] for row in ow.merged_corpus(kept, other_room)] == ["one", "two"]
    assert [row["content"] for row in ow.merged_corpus(kept, same_room)] == ["one"]


def test_two_replies_to_one_message_keep_one_target_row_beside_the_first():
    first = [ow._row("Yes, this one.", source="owner_mailbox", carrier="ctx", ref="msg m-1"),
             ow._row(TARGET["text"], source=ow.REPLY_TARGET, carrier="ctx", ref=TARGET["address"], author="Ouroboros")]
    second = [ow._row("And this too.", source="owner_mailbox", carrier="ctx", ref="msg m-2"),
              ow._row(TARGET["text"], source=ow.REPLY_TARGET, carrier="ctx", ref=TARGET["address"], author="Ouroboros")]
    assert [row["ref"] for row in ow._deduped(first + second)] == ["msg m-1", TARGET["address"], "msg m-2"]


@pytest.mark.parametrize("rooms, kept", [(("100", "200"), ["room one", "room two"]), (("100", "100"), ["room one"]),
                                         (("100", ""), ["room one"])])
def test_one_client_id_in_two_rooms_is_two_messages(rooms, kept):
    """A client id is unique only within its room (a place's message ids repeat across its chats): two rows naming two
    rooms are two messages; the same room, or a carrier that names none (the mailbox), is one message, kept once."""
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows

    rows = owner_corpus_rows({"later": [
        {"source": "owner_mailbox", "content": "room one", "client_message_id": "42", "chat_id": rooms[0]},
        {"source": "owner_mailbox", "content": "room two", "client_message_id": "42", "chat_id": rooms[1]}]})
    ctx = SimpleNamespace(task_metadata={"objective_author": {"kind": "continuation"}, "owner_corpus": rows}, task_id="t")
    _initialize_owner_directives(ctx, [{"role": "user", "content": "work order"}])
    assert [row["content"] for row in ctx._owner_directives] == kept


# --- a cite is verified by provenance alone ------------------------------------------------------------------------


def test_cited_owner_basis_accepts_only_my_humans_bytes_that_reached_this_run():
    """Both directions at the verifier's seam: my human's exact words from their confirmed account (the opening event,
    a later arrival, a Main message into the run) verify, emphasis markers aside; a colleague's bytes, a paraphrase,
    the message they replied to and words that never reached this run refuse, typed. The host reads no meaning."""
    ctx = SimpleNamespace(task_id="focus", task_metadata={}, _owner_directives=[
        {"source": ow.PLACE_CONFIRMED, "content": "Проверь экономику **сегодня**", "carried": True, "msg_id": "chat 7 / e1",
         "reply_to": {"address": "platform message m-1 in this room", "author": "", "text": "Deploy the hotfix now"}},
        {"source": "owner_mailbox", "content": "And tell me the cost", "msg_id": "mail-1"},
        {"source": "place_event_context", "content": "<@U2> please update my experiment"},
        {"source": "initial_text", "content": "[FOCUS] frame"}])
    target = {"address": "platform message m-1 in this room", "author": "", "text": "Deploy the hotfix now"}
    place = ("place_owner", "Проверь экономику **сегодня**", "chat 7 / e1", target)
    accepted = {"Проверь экономику сегодня": place, "Проверь экономику **сегодня**": place,
                "And tell me the cost": ("owner_mailbox", "And tell me the cost", "msg mail-1", None)}
    for words, (source, whole, ref, reply_to) in accepted.items():  # the whole message, the span named, the real source
        basis, error = ow.cited_owner_basis(ctx, words)
        assert error == "" and basis == {"source": source, "content": whole, "cited": words, "basis": "cited", "carried": True,
                                         "msg_id": ref, **({"reply_to": reply_to} if reply_to else {})}, words
    for words in ("please update my experiment", "Deploy the hotfix now", "Проверь экономику завтра", "[FOCUS] frame",
                  "Words nobody wrote here"):
        basis, error = ow.cited_owner_basis(ctx, words)
        assert basis is None and error.startswith("owner_words were not found verbatim"), words
    assert ow.cited_owner_basis(ctx, "") == (None, "") and ow.cited_owner_basis(SimpleNamespace(), "x")[0] is None
    assert ow.PLACE_CONFIRMED not in ow.OWNER_SOURCES and "place_owner" in ow.OWNER_SOURCES


def test_a_legacy_form_keeps_its_identity_and_data_without_offering_a_citation():
    from ouroboros.answer_facts import unrecorded_entry_text

    card_id = "card_0123456789abcdef"
    values = {"from": "elm grove", "to": "reed bed"}
    target = {"card_id": card_id, "address": f"card {card_id} of task elm-desk",
              "pressed_label": "Save", "submitted_values": values}
    original = {"source": "owner_card_input", "msg_id": "elm-submission", "source_task_id": "elm-desk",
                "content": unrecorded_entry_text("Save"), "reply_to": target}
    for alternative in ({}, {"content": "elm grove"},
                        {"reply_to": {**target, "submitted_values": {"single": "elm grove\nreed bed"}}}):
        assert ow.merged_corpus([original], [{**original, **alternative}]) == [original]
    other_card = "card_fedcba9876543210"
    # A contradictory identity must not be hidden by a shared delivery label, even with the old Reply address.
    for unrelated in ({"source_task_id": "reed-desk"}, {"reply_to": {**target, "card_id": other_card}},
                      {"source_task_id": "reed-desk", "reply_to": {**target, "address": f"card {card_id} of task reed-desk"}},
                      {"reply_to": {**target, "card_id": other_card, "address": f"card {other_card} of task elm-desk"}}):
        different = {**original, **unrelated}
        assert ow.merged_corpus([original], [different]) == [original, different]
    other = {**original, "msg_id": "second-elm-submission"}
    assert ow.merged_corpus([original], [other]) == [original, other]
    addressed = {**original, "client_message_id": "elm-inbox", "chat_id": "7"}
    same_client = {**addressed, "msg_id": other["msg_id"]}
    assert ow.merged_corpus([addressed], [same_client]) == [addressed]
    another_room = {**same_client, "chat_id": "8"}
    assert ow.merged_corpus([addressed], [another_room]) == [addressed, another_room]
    anonymous = {**original, "msg_id": ""}
    assert ow.merged_corpus([anonymous], [dict(anonymous)]) == [anonymous]
    different_anonymous = {**anonymous, "reply_to": {**target, "submitted_values": {"from": "another grove"}}}
    assert ow.merged_corpus([anonymous], [different_anonymous]) == [anonymous, different_anonymous]
    boolean, number = [{**anonymous, "reply_to": {**target, "submitted_values": {"plot": {"selected": value}}}}
                       for value in (True, 1)]
    assert ow.merged_corpus([boolean], [dict(boolean)]) == [boolean]
    [first, second] = ow.merged_corpus([boolean], [number])
    assert first["reply_to"]["submitted_values"]["plot"]["selected"] is True
    assert type(second["reply_to"]["submitted_values"]["plot"]["selected"]) is int
    parent = SimpleNamespace(task_id="elm-parent", task_metadata={}, _owner_directives=[first, second])
    reader = SimpleNamespace(task_id="elm-helper", task_metadata=ow.governing_words_for_schedule(parent))
    [first, second] = ow.safety_sources(reader)
    assert first["reply_to"]["submitted_values"]["plot"]["selected"] is True
    assert type(second["reply_to"]["submitted_values"]["plot"]["selected"]) is int

    # Matching delivery aliases or rendered labels cannot join two different proved submissions or lend a clock.
    proved = {**addressed, "answer_submission": "a" * 64, "row_sha256": "c" * 64}
    stamped = {**addressed, "answer_submission": "b" * 64, "row_sha256": "d" * 64,
               "answer_accepted_at": "2026-11-20T12:00:00+00:00",
               "reply_to": {**target, "submitted_values": {"from": "another grove"}}}
    for first, second in ((addressed, stamped), (proved, stamped), (stamped, addressed), (stamped, proved)):
        assert ow.merged_corpus([first], [second]) == [first, second]
    raw_only = [{key: value for key, value in row.items() if key != "answer_submission"} for row in (proved, stamped)]
    assert ow.merged_corpus(raw_only[:1], raw_only[1:]) == raw_only
    twin = {**proved, "row_sha256": "e" * 64, "answer_accepted_at": stamped["answer_accepted_at"]}
    assert ow.merged_corpus([proved], [twin]) == [{**proved, "answer_accepted_at": stamped["answer_accepted_at"]}]

    rows = ow.merged_corpus([addressed], [same_client])
    [row] = rows
    assert row["reply_to"]["submitted_values"] == values and row["reply_to"]["address"] == target["address"]
    assert "entered_fields" not in row["reply_to"] and "basis" not in row and "cited" not in row
    ctx = SimpleNamespace(task_id="elm-reader", task_metadata={}, _owner_directives=rows)
    for text in ("grove", "reed bed", "grove\nreed", "Save"):
        assert not ow.owner_words_contain(ctx, text) and ow.cited_owner_basis(ctx, text)[0] is None


@pytest.mark.parametrize("carrier", ["start", "restored", "inherited"])
@pytest.mark.parametrize("conflict", [None, "asker", "card", "reply"])
def test_legacy_card_alias_preserves_conflicting_evidence_at_its_consumers(carrier, conflict):
    from ouroboros.answer_facts import unrecorded_entry_text
    from ouroboros.loop_messages import _initialize_owner_directives

    card_id = "card_0123456789abcdef"
    target = {"card_id": card_id, "address": f"card {card_id} of task elm-desk", "form": True,
              "pressed_label": "Save", "submitted_values": {"plot": "elm grove"}}
    first = {"source": "owner_card_input", "msg_id": "elm-delivery", "source_task_id": "elm-desk",
             "content": unrecorded_entry_text("Save"), "reply_to": target}
    second = {**first, **{
        None: {}, "asker": {"source_task_id": "reed-desk"},
        "card": {"reply_to": {**target, "card_id": "card_fedcba9876543210"}},
        "reply": {"reply_to": {**target, "address": f"card {card_id} of task reed-desk"}},
    }[conflict]}

    def evidence(row):
        reply = row["reply_to"]
        return row["source_task_id"], reply["card_id"], reply["address"], reply["submitted_values"]

    incoming = [first, second]
    expected = [evidence(row) for row in incoming if row is first or conflict]
    ctx = SimpleNamespace(task_id="reader", task_metadata={})
    if carrier == "start":
        ctx.task_metadata = {"objective_author": {"kind": "task"}, "owner_corpus": incoming}
        _initialize_owner_directives(ctx, [{"role": "user", "content": "Drafted work"}])
        assert [evidence(row) for row in ctx._owner_directives] == expected
    elif carrier == "restored":  # Already-seeded directives exercise the Safety reader independently of the writer.
        ctx._owner_directives = incoming
    else:
        parent = SimpleNamespace(task_id="caller", task_metadata={}, _owner_directives=incoming)
        ctx.task_metadata = ow.governing_words_for_schedule(parent)
        assert len(ctx.task_metadata[ow.FIELD]) == len(expected)

    identities = {}
    readings = ow.safety_sources(ctx, _private=True, _ids=identities)
    assert [evidence(row) for row in readings] == expected
    assert all(not {"row_sha256", "answer_submission", "answer_accepted_at", "cited_by_this_call"} & row.keys()
               for row in readings)
    assert bool(identities) is (conflict is None), "a disputed delivery alias cannot name either reading"


def test_drafted_start_keeps_a_legacy_button_citation_once_without_certifying_it():
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.tools.control_routing import _attach_drafted_objective

    card_id, label = "card_0123456789abcdef", "Catalogue the blue reeds"
    press = {"source": "owner_press", "content": label, "msg_id": "first-press", "source_task_id": "elm-desk",
             "reply_to": {"card_id": card_id, "address": f"card {card_id} of task elm-desk",
                          "form": False, "pressed_label": label}}
    another = {**press, "msg_id": "second-press"}
    parent = SimpleNamespace(task_id="caller", task_metadata={}, _owner_directives=[press, another])
    cite, error = ow.cited_owner_basis(parent, label)
    assert not error and cite["msg_id"] == press["msg_id"]
    event = {}
    _attach_drafted_objective(parent, event, owner_basis=cite)
    assert event["owner_corpus"] == [{**press, "basis": "cited", "cited": label}, another]

    child = SimpleNamespace(task_id="new-work", task_metadata=event)
    _initialize_owner_directives(child, [{"role": "user", "content": "Drafted work"}])
    first, second = ow.safety_sources(child, _private=True)
    assert first["basis"] == "cited" and first["cited"] == label and "cited" not in second
    assert all(row["source"] == "owner_press" and not {"row_sha256", "answer_accepted_at", "answer_submission"} & row.keys()
               for row in (first, second))
    assert not ow.owner_words_contain(child, label)


@pytest.mark.parametrize("reverse", [False, True], ids=["matching-first", "other-first"])
@pytest.mark.parametrize("conflict", [None, "asker", "card"], ids=["matching", "wrong-asker", "wrong-card"])
def test_a_held_card_only_dates_its_own_legacy_reading(tmp_path, monkeypatch, reverse, conflict):
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, card_input
    from ouroboros.card_store import owner_press_text, press_snapshot, record_submission, write_card
    from ouroboros.owner_relay import owner_row_address, owner_row_identity

    accepted = "2026-09-30T05:41:00+00:00"
    monkeypatch.setattr("ouroboros.card_store.utc_now_iso", lambda: accepted)
    card = write_card(tmp_path, chat_id=1, task_id="elm-desk", title="Choose a plot", fallback_text="Choose a plot",
                      kind="components", body={"components": []})
    card_id = card["card_id"]
    stored = record_submission(tmp_path, card_id, request_id="plot-1", action_id="save", label="Save",
                               values={"plot": "1"}, once=False, revision=1)["submission"]
    physical = {"direction": "in", "chat_id": 1, "ts": TS,
                "client_message_id": f"card_input:{card_id}:plot-1",
                "text": owner_press_text("Save", stored["values"]),
                "card_press": {"task_id": "elm-desk", "card_id": card_id, "request_id": "plot-1",
                               "submission": press_snapshot(stored)}}
    # A legacy reader already used the neutral display for unrecorded form fields but did not carry the clock or digest.
    address = owner_row_address(physical)
    reading = card_input(physical, tmp_path)
    plain = {key: value for key, value in reading.items() if key not in (ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION)}
    matching = {**plain, "msg_id": address}
    other = dict(matching)
    if conflict:
        card_facts = _legacy_living_form("1", asker="reed-desk" if conflict == "asker" else "elm-desk",
                                        card_id="card_fedcba9876543210" if conflict == "card" else card_id)
        other.update(source_task_id=card_facts["source_task_id"],
                     reply_to={**card_facts["reply_to"], "form": True})
    pair = [matching, other]
    ctx = SimpleNamespace(task_id=ROOT, task_metadata={}, drive_root=tmp_path,
                          _owner_directives=pair[::-1] if reverse else pair,
                          _held_owner_messages={address: physical})
    # Read the directives as the caller does, without adding the held chat row as a second, independent source.
    rows = [row for row in ow.directive_owner_rows(ctx) if row["source"] == ow.OWNER_CARD_INPUT]
    assert len(rows) == (2 if conflict else 1)
    [proved] = [row for row in rows if row.get("row_sha256")]
    assert (proved["answer_input"]["card_id"], proved["answer_input"]["source_task_id"]) == (card_id, "elm-desk")
    assert proved["row_sha256"] == owner_row_identity(physical)["row_sha256"]
    assert proved["ts"] == TS and proved[ANSWER_ACCEPTED_AT] == accepted
    if conflict:
        [unproved] = [row for row in rows if not row.get("row_sha256")]
        assert unproved["answer_input"]["source_task_id"] == other["source_task_id"]
        assert unproved["answer_input"]["card_id"] == other["reply_to"]["card_id"]
        assert not unproved["ts"] and ANSWER_ACCEPTED_AT not in unproved and ANSWER_SUBMISSION not in unproved


@pytest.mark.parametrize("reader", ["start", "helper", "safety"])
def test_legacy_deliveries_with_one_alias_keep_both_recorded_timestamps(reader):
    from ouroboros.answer_facts import unrecorded_entry_input
    from ouroboros.loop_messages import _initialize_owner_directives

    stamps = [TS, "2026-09-30T05:42:00+00:00"]
    first = unrecorded_entry_input(_legacy_living_form("1"))
    rows = [{**first, "msg_id": "card_input:card_0123456789abcdef:plot-1", "ts": ts} for ts in stamps]
    assert ow.merged_corpus(rows[:1], rows[1:]) == rows
    ctx = SimpleNamespace(task_id=ROOT, task_metadata={})
    if reader == "start":
        ctx.task_metadata = {"objective_author": {"kind": "task"}, "owner_corpus": rows}
        _initialize_owner_directives(ctx, [{"role": "user", "content": "Catalogue the plots"}])
        seen = ctx._owner_directives
    else:
        ctx._owner_directives = rows
        seen = ow.governing_words_for_schedule(ctx)[ow.FIELD] if reader == "helper" else ow.safety_sources(ctx)
    assert [row["ts"] for row in seen if row["source"] == ow.OWNER_CARD_INPUT] == stamps


def test_a_helper_reads_both_typed_values_from_legacy_forms_without_delivery_ids():
    rows = [_legacy_living_form(value) for value in ("1", 1)]
    parent = SimpleNamespace(task_id=ROOT, task_metadata={}, _owner_directives=rows)
    helper = SimpleNamespace(task_id="helper", task_metadata=ow.governing_words_for_schedule(parent))
    readings = [row for row in ow.safety_sources(helper) if row["source"] == ow.OWNER_CARD_INPUT]
    assert [row["reply_to"]["submitted_values"] for row in readings] == [{"plot": "1"}, {"plot": 1}]
    assert all(not row.get("msg_id") and "entered_fields" not in row["reply_to"] for row in readings)


def _legacy_forwarded_form_receipt(card_id, value):
    from ouroboros.card_store import owner_press_text

    # The old owner_text forwarding route carried the client id structurally and retained the mailbox clock.
    client = f"card_input:{card_id}:legacy"
    values = {"plot": value}
    return {"kind": "owner_text", "msg_id": f"{client}:{ROOT}", "client_message_id": client,
            "ts": "2026-09-30T05:43:00+00:00", "text": owner_press_text("Save", values),
            "card_press": {"card_id": card_id, "task_id": "elm-desk", "request_id": "legacy",
                           "submission": {"title": "Choose a plot", "label": "Save", "form": True, "values": values}}}


def _interrupt_with_form_mail(tmp_path, receipt, **fields):
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.task_results import load_task_result
    from tests._owner_continue_helpers import _interrupted

    # The terminal writer captures the mailbox itself. Use the old writer's exact line on disk.
    if receipt:
        path = _mailbox_path(tmp_path, ROOT)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    _interrupted(tmp_path, ROOT, **fields)
    mail = load_task_result(tmp_path, ROOT)["owner_mailbox"]
    assert mail["read_complete"] and [json.loads(line) for line in mail["rows"]] == ([receipt] if receipt else [])


@pytest.mark.parametrize("carrier", ["start", "terminal"])
@pytest.mark.parametrize(("named", "with_receipt"), [
    pytest.param(True, False, id="one-alias-two-times"),
    pytest.param(False, False, id="anonymous-typed-values"),
    pytest.param(True, True, id="one-alias-two-times-with-mail"),
])
def test_legacy_form_occurrences_survive_two_continues(tmp_path, monkeypatch, carrier, named, with_receipt):
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, card_input, unrecorded_entry_text
    from ouroboros.card_store import owner_press_text, press_snapshot, record_submission, write_card
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import owner_row_identity
    from ouroboros.post_task_synthesis import capture_task_inputs
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    card = write_card(tmp_path, chat_id=7, task_id="elm-desk", title="Choose a plot", fallback_text="Choose a plot",
                      kind="components", body={"components": []})
    card_id = card["card_id"]
    stamps = (TS, "2026-09-30T05:42:00+00:00") if named else (None, None)
    values = ("1", "1") if named else ("1", 1)
    receipt = _legacy_forwarded_form_receipt(card_id, "1") if with_receipt else None
    alias = receipt["msg_id"] if receipt else f"card_input:{card_id}:legacy" if named else None
    alias_fields = {"msg_id": alias} if alias else {}
    if receipt:
        alias_fields["client_message_id"] = receipt["client_message_id"]
    forms = [{**_legacy_living_form(value, card_id=card_id), **alias_fields, **({"ts": ts} if ts else {})}
             for value, ts in zip(values, stamps)]
    letter = {"source": "owner_mailbox", "msg_id": "letter-1", "content": "Keep the map with the report."}
    accepted = record_submission(tmp_path, card_id, request_id="current", action_id="save", label="Save",
                                 values={"plot": "later"}, entered=[], once=False, revision=1)["submission"]
    physical = {"direction": "in", "chat_id": 7, "ts": accepted["at"], "text": owner_press_text("Save", accepted["values"]),
                "client_message_id": f"card_input:{card_id}:current", "card_press": {"task_id": "elm-desk",
                "card_id": card_id, "request_id": "current", "submission": press_snapshot(accepted)}}
    strong = {**card_input(physical, tmp_path), "row_sha256": owner_row_identity(physical)["row_sha256"],
              "msg_id": (alias if named and not receipt else physical["client_message_id"]), "ts": physical["ts"]}
    # Both readings and an actual accepted form survive. Exact repeats across carriers do not grow the corpus.
    rows = [*forms, dict(forms[0]), letter, dict(letter), strong]
    if carrier == "start":
        _interrupt_with_form_mail(tmp_path, receipt, metadata={"owner_corpus": rows})
    else:
        inputs = capture_task_inputs(SimpleNamespace(_owner_directives=rows), {"id": ROOT}, tmp_path, [])
        _interrupt_with_form_mail(tmp_path, receipt, review_evidence={"task_inputs": inputs})

    def check_retained(corpus):
        legacy = [row for row in corpus if row.get("reply_to", {}).get("card_id") == card_id
                  and not row.get(ANSWER_SUBMISSION)]
        assert [(row.get("msg_id") or None, row.get("ts") or None,
                 json.dumps(row["reply_to"]["submitted_values"]["plot"])) for row in legacy] == [
                     (alias, ts, json.dumps(value)) for value, ts in zip(values, stamps)]
        assert all(not {"row_sha256", ANSWER_ACCEPTED_AT, "cited", "words"} & row.keys()
                   and "entered_fields" not in row["reply_to"] for row in legacy)
        [current] = [row for row in corpus if row.get("row_sha256") == strong["row_sha256"]]
        assert (current[ANSWER_SUBMISSION], current[ANSWER_ACCEPTED_AT]) == (strong[ANSWER_SUBMISSION], accepted["at"])
        assert [row["content"] for row in corpus if row.get("msg_id") == letter["msg_id"]] == [letter["content"]]

    predecessor = ROOT
    for hop in range(2):
        nonce = f"{NONCE}-{hop}"
        ack = admit_continuation(predecessor, action_nonce=nonce)
        assert ack["ok"], ack
        successor = ack["successor_task_id"]
        assert admit_continuation(predecessor, action_nonce=nonce)["successor_task_id"] == successor
        [queued] = [row for row in workers.PENDING if row["id"] == successor]
        metadata = load_task_result(tmp_path, successor)["metadata"]
        later = metadata["continuation"]["owner_sources"]["later"]
        check_retained(later)
        check_retained(metadata["owner_corpus"])
        notice = unrecorded_entry_text("Save")
        assert queued["text"].count(notice) == (3 if receipt else 2)
        if receipt:
            for stamp in stamps:
                assert f"- {stamp} Host record: {notice}" in queued["text"]
            assert f"- received {receipt['ts']} Host record: {notice}" in queued["text"]
            [kept] = [row for row in metadata["owner_corpus"] if row.get("msg_id") == alias and row.get(ANSWER_SUBMISSION)]
            assert kept["ts"] == kept["received"] == receipt["ts"] and ANSWER_ACCEPTED_AT not in kept
            assert kept["source"] == ow.OWNER_CARD_INPUT and kept["reply_to"]["submitted_values"] == {"plot": "1"}
            [exact] = [row["exact_row"] for row in later if row.get("msg_id") == alias and row.get(ANSWER_SUBMISSION)]
            assert json.loads(exact) == receipt
        ctx = SimpleNamespace(task_id=successor, task_metadata=metadata, drive_root=tmp_path)
        _initialize_owner_directives(ctx, [{"role": "user", "content": queued["text"]}])
        assert all(row["source"] == ow.OWNER_CARD_INPUT for row in ctx._owner_directives
                   if row.get("reply_to", {}).get("card_id") == card_id and not row.get(ANSWER_SUBMISSION))
        assert not ow.owner_words_contain(ctx, "1")
        inputs = capture_task_inputs(ctx, queued, tmp_path, [])
        check_retained(inputs["owner_requirements_and_decisions"])
        workers.PENDING.clear()
        write_task_result(tmp_path, successor, "cancelled", result="interrupted", review_evidence={"task_inputs": inputs},
                          cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
        predecessor = successor


@pytest.mark.parametrize(("carrier", "proof", "mail"), [
    pytest.param("start", "rival", "embedded", id="start-same-client-request"),
    pytest.param("terminal", "rival", "embedded", id="terminal-same-client-request"),
    pytest.param("start", "alias", "embedded", id="start-bare-alias-only"),
    pytest.param("terminal", "alias", "embedded", id="terminal-bare-alias-only"),
    pytest.param("late-client", "rival", "embedded", id="client-only-on-later-copy"),
    pytest.param("early-client", "rival", "embedded", id="client-only-on-earlier-copy"),
    pytest.param("start", "rival", "reference", id="start-reference-only-mail"),
    pytest.param("terminal", "rival", "reference", id="terminal-reference-only-mail"),
    pytest.param("late-client", "match", "reference", id="matching-reference-and-later-copy"),
])
def test_continue_checks_legacy_form_rivals_against_exact_forwarded_mail(tmp_path, monkeypatch, carrier, proof, mail):
    from ouroboros.card_store import record_submission, write_card
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    card_id = "card_0123456789abcdef"
    value = "1" if proof == "match" else 1
    if mail == "reference":
        card = write_card(tmp_path, chat_id=7, task_id="elm-desk", title="Choose a plot", fallback_text="Choose a plot",
                          kind="components", body={"components": []})
        card_id = card["card_id"]
        record_submission(tmp_path, card_id, request_id="legacy", action_id="save", label="Save",
                          values={"plot": value}, once=False, revision=1)
    receipt = _legacy_forwarded_form_receipt(card_id, value)
    if mail == "reference":
        del receipt["card_press"]["submission"]
    form = {**_legacy_living_form("1", card_id=card_id), "msg_id": receipt["msg_id"], "ts": TS}
    addressed = {**form, "client_message_id": receipt["client_message_id"]}
    row = form if proof == "alias" else addressed
    started, captured = {"start": ([row], []), "terminal": ([], [row]),
                         "late-client": ([form], [addressed]), "early-client": ([addressed], [form])}[carrier]
    _interrupt_with_form_mail(tmp_path, receipt, metadata={"owner_corpus": started},
                              review_evidence={"task_inputs": {"owner_requirements_and_decisions": captured}})

    ack = admit_continuation(ROOT, action_nonce=NONCE)
    if proof == "rival":
        assert ack == {"ok": False, "error": "owner_source_missing", "gaps": ["owner_message_identity_conflict"]}
        assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, ROOT)
    else:
        assert ack["ok"], ack
        successor = load_task_result(tmp_path, ack["successor_task_id"])
        forms = [row for row in successor["metadata"]["owner_corpus"] if row.get("msg_id") == receipt["msg_id"]]
        assert {row["ts"]: json.dumps(row["reply_to"]["submitted_values"]) for row in forms} == {
            TS: '{"plot": "1"}', receipt["ts"]: json.dumps({"plot": value})}
        assert len(forms) == 2 and all(row["source"] == ow.OWNER_CARD_INPUT and "words" not in row for row in forms)


@pytest.mark.parametrize(("carrier", "rival"), [
    pytest.param("reference", False, id="current-matching"),
    pytest.param("reference", True, id="current-typed-rival"),
    pytest.param("pre-stamp", False, id="pre-stamp-matching"),
    pytest.param("pre-stamp", True, id="pre-stamp-typed-rival"),
    pytest.param("partial", False, id="enriched-empty-form-matching"),
    pytest.param("partial", True, id="enriched-empty-form-rival"),
    pytest.param("unknown-kind", False, id="unresolved-old-press-without-form-evidence"),
])
def test_continue_compares_new_reading_with_chained_reference_only_mail(tmp_path, monkeypatch, carrier, rival):
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION
    from ouroboros.card_store import record_submission, write_card
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    card = write_card(tmp_path, chat_id=7, task_id="elm-desk", title="Choose a plot", fallback_text="Choose a plot",
                      kind="components", body={"components": []})
    card_id = card["card_id"]
    embedded = carrier in ("partial", "unknown-kind")
    values = {} if embedded else {"plot": "1"}
    accepted = (record_submission(tmp_path, card_id, request_id="legacy", action_id="save", label="Save",
                                  values=values, once=False, revision=1)["submission"]
                if carrier != "unknown-kind" else None)
    receipt = _legacy_forwarded_form_receipt(card_id, "1")
    if embedded:
        receipt["text"] = "Save"
        receipt["card_press"]["submission"] = {"label": "Save", "values": {}}
    else:
        del receipt["card_press"]["submission"]
    _interrupt_with_form_mail(tmp_path, receipt)
    first = admit_continuation(ROOT, action_nonce=NONCE)
    assert first["ok"], first
    predecessor = first["successor_task_id"]
    metadata = load_task_result(tmp_path, predecessor)["metadata"]
    [kept] = [row for row in metadata["continuation"]["owner_sources"]["later"] if row.get("exact_row")]
    assert json.loads(kept["exact_row"]) == receipt
    assert kept["ts"] == kept["received"] == receipt["ts"]
    if accepted is not None:
        assert kept[ANSWER_ACCEPTED_AT] == accepted["at"]
        assert kept["reply_to"]["form"] is True and kept["reply_to"]["submitted_values"] == values
    else:
        assert kept["reply_to"].get("form") is None and "submitted_values" not in kept["reply_to"]

    if carrier == "pre-stamp":
        # The pre-stamp writer kept exact_row on later, and seeded the same typed reading in owner_corpus.
        [seed] = [row for row in metadata["owner_corpus"] if row.get("msg_id") == receipt["msg_id"]]
        assert seed["reply_to"] == kept["reply_to"] and "exact_row" not in seed
        for row in (kept, seed):
            del row[ANSWER_SUBMISSION], row[ANSWER_ACCEPTED_AT]

    form = {**_legacy_living_form(1, card_id=card_id), "msg_id": receipt["msg_id"],
            "client_message_id": receipt["client_message_id"], "ts": TS}
    form["reply_to"]["submitted_values"] = {"plot": 1} if rival or accepted is None else values
    workers.PENDING.clear()
    write_task_result(tmp_path, predecessor, "cancelled", result="interrupted", metadata=metadata,
                      review_evidence={"task_inputs": {"owner_requirements_and_decisions": [form]}},
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    assert not load_task_result(tmp_path, predecessor)["owner_mailbox"]["rows"]

    def unexpected_card_lookup(*_args):
        pytest.fail("Continue already retained the exact forward and its resolved form facts")

    monkeypatch.setattr("ouroboros.card_store.load_card", unexpected_card_lookup)
    second = admit_continuation(predecessor, action_nonce=f"{NONCE}-again")
    if rival:
        assert second == {"ok": False, "error": "owner_source_missing", "gaps": ["owner_message_identity_conflict"]}
        assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, predecessor)
    else:
        assert second["ok"], second
        successor = load_task_result(tmp_path, second["successor_task_id"])
        rows = successor["metadata"]["continuation"]["owner_sources"]["later"]
        [forward] = [row for row in rows if row.get("exact_row")]
        [legacy] = [row for row in rows if row.get("msg_id") == receipt["msg_id"] and not row.get("exact_row")]
        assert json.loads(forward["exact_row"]) == receipt and forward["ts"] == forward["received"] == receipt["ts"]
        for key in (ANSWER_SUBMISSION, ANSWER_ACCEPTED_AT):
            assert (key in forward, forward.get(key)) == (key in kept, kept.get(key))
        assert forward["reply_to"] == kept["reply_to"]
        assert legacy["ts"] == TS and legacy["reply_to"]["submitted_values"] == form["reply_to"]["submitted_values"]
        assert not {ANSWER_SUBMISSION, ANSWER_ACCEPTED_AT, "received", "words"} & legacy.keys()


def test_continue_refuses_rival_legacy_form_data_under_one_physical_identity(tmp_path, monkeypatch):
    from ouroboros.answer_facts import unrecorded_entry_input
    from ouroboros.chat_chain import source_row_id
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    physical = _stored(tmp_path, "Save", "one-physical-reading")
    rows = [{**unrecorded_entry_input(_legacy_living_form(value)), "row_sha256": source_row_id(physical), "ts": TS}
            for value in ("1", 1)]
    _interrupted(tmp_path, ROOT, owner_mailbox={"read_complete": True, "rows": []},
                 metadata={"owner_corpus": rows[:1]},
                 review_evidence={"task_inputs": {"owner_requirements_and_decisions": rows[1:]}})
    assert admit_continuation(ROOT, action_nonce=NONCE) == {
        "ok": False, "error": "owner_source_missing", "gaps": ["owner_message_identity_conflict"]}
    assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, ROOT)
