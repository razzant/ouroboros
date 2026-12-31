"""Seams of a Reply on a letter part: what a session's START already gave against a late frame, which local work
hears a Reply on a helper's card, how often the JSON of a Safety check and of Main's authority gives its words, which
read a Safety return names for a long part, how a flat list names a part it prints once, which sources a Project's words
leave unread, and what a drafted start keeps of the part its folded opening replied to. Invented letters and words on a
temporary data root."""
import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain, delegate_continuation, dialogue_store, held_notes, owner_words, safety, work_reply
from ouroboros import peer_letter_reply as peer
from ouroboros.chat_references import delivery_reply, ingress_reply, stored_reply
from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.conversation_lease import open_author_intake
from ouroboros.delegate_interactions import _owed
from ouroboros.delegate_message_store import placement_text
from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
from ouroboros.main_context_authority import project_main_task_authority
from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
from ouroboros.owner_relay import (
    _quote_body,
    _rows_to_carry,
    owner_quote,
    owner_row_address,
    owner_row_source,
    write_relay,
)
from ouroboros.owner_words import carried_owner_corpus, governing_words_for_schedule, safety_owner_ids, safety_sources
from ouroboros.peer_letters import quoted_letter
from ouroboros.presence_authority import PresenceCapabilityCeiling, PresenceToolGrant, presence_ceiling_payload
from ouroboros.presence_capabilities import PresenceArgumentBinding
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.reply_source import append_opening_reply, captured_selection
from ouroboros.safety_evidence import fit_check_prompt
from ouroboros.safety_records import NO_READER, returned_sources
from ouroboros.store import StoreBusy
from ouroboros.subagent_work_order import assignment_instructions, start_owner_evidence
from ouroboros.task_results import write_task_result
from ouroboros.tools.chronicle import _memory_read
from ouroboros.tools.control_routing import _attach_drafted_objective
from tests._dialogue import healthy_main_fixture as healthy_main_fixture  # noqa: F401
from tests._helper_owner_words_shared import _drain, _root
from tests._peer_letter_reply import _row as _card
from tests._peer_letter_reply import _selection

# 270,006 bytes of UTF-8: one Safety check (512,000) has room for these words once, not twice.
LONG = "起" + "海港灯塔" * 22_500 + "终"


def _accepted(root, card, part, words, ts, room=1):
    """One accepted web Reply of ``words`` on ``part`` of ``card``: the saved owner row and the door's delivery."""
    delivered = ingress_reply(root, _selection(card, part), web_chat_id=room)
    row = {"chat_id": room, "direction": "in", "source": "web", "ts": ts, "text": words,
           "client_message_id": f"reply-{part}", "reply_to": stored_reply(delivered)}
    return row, delivered


@pytest.mark.parametrize("answer", ["Noted.", ""], ids=["equal-words", "given-empty"])
def test_a_late_frame_gives_only_the_part_start_could_not_read(tmp_path, monkeypatch, healthy_main, answer):
    card = _card(tmp_path, state="done", reply="given", text="Noted.", answer=answer, to="Sample Peer")
    letter, delivered = _accepted(tmp_path, card, "letter", "Check this.", "2026-12-21T10:12:00+00:00")
    # The letter Reply keeps its acceptance capture; the answer Reply holds only the public locator and rereads.
    letter["_owner_reply_target"] = captured_selection(tmp_path, letter, delivered)
    reply, _ = _accepted(tmp_path, card, "answer", "Check this.", "2026-12-21T10:13:00+00:00")
    ctx = _root(tmp_path, metadata={}, owner_said=False)
    ctx._held_owner_messages = {owner_row_address(row): row for row in (letter, reply)}

    def start():
        evidence = {}
        text = assignment_instructions(ctx, start_rows=evidence)
        return text, start_owner_evidence(evidence)["start_owner_evidence"]

    def owed(started, frames=()):
        # The run's START record is what that render attested.
        monkeypatch.setattr(delegate_continuation, "run_start_evidence", lambda *_a: (
            set(started["rows"]), set(started["frames"]), [tuple(body) for body in started["bodies"]]))
        return _owed(tmp_path, "synthetic-run", list(frames), {}, _rows_to_carry(ctx, tmp_path))

    def busy(*_args, **_kwargs):
        raise StoreBusy("test", reason="contention")

    with monkeypatch.context() as unread:
        unread.setattr(peer, "resolve_row", busy)
        text, started = start()
    assert text.count("Noted.") == 1  # the captured letter; the answer could not be read
    [(address, frame, went)] = owed(started)
    assert address == owner_row_address(reply)  # START already gave the letter Reply whole
    late = frame["projected_reply"]
    assert (late["letter_part"], late["author"], late["text"], late["source_available"]) == (
        "answer", "Sample Peer", answer, True)
    assert peer.captured(late)["words"] == answer
    body, marker = placement_text(frame, address, went, tmp_path)
    assert "unread" not in marker and answer in body
    assert "Check this." not in body  # START showed these words; the frame names them instead of repeating them
    assert owed(started, [{"outcome": "delivered", "frame": {"message_id": "first", "owner_words": marker}}]) == []

    text, started = start()
    assert text.count("Noted.") == (2 if answer else 1)  # equal words of the two sides stay two parts
    assert owed(started) == []


def test_a_reply_on_a_helpers_letter_card_reaches_its_local_root(tmp_path, healthy_main):
    (tmp_path / "memory" / "owner_mailbox").mkdir(parents=True, exist_ok=True)
    root = {"id": "local-root", "chat_id": 1, "delegation_role": "root", "root_task_id": "local-root"}
    write_task_result(tmp_path, "local-root", "running", chat_id=1, title="local-root", delegation_role="root",
                      root_task_id="local-root")
    helper = {"parent_task_id": "local-root", "root_task_id": "local-root", "delegation_role": "subagent"}
    write_task_result(tmp_path, "helper-work", "completed", chat_id=1, title="helper-work", **helper)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"local-root": {"task": root, "attempt": 1}}, PENDING=[])
    assert open_author_intake(tmp_path, "local-root", "work:local-root", attempt=1)
    card = _card(tmp_path, roles={"task_id": "helper-work", **helper}, direct=False, state="done", reply="given",
                 answer="Figures checked.", to="Sample Peer")

    row, delivered = _accepted(tmp_path, card, "answer", "Please verify once more.", "2026-12-21T10:12:00+00:00")
    assert (delivered["work_task_id"], delivered["target_home"]) == ("helper-work", "work")
    dialogue_store.append(tmp_path, "chat", row)
    delivery = work_reply.route_work_reply(ctx, delivered, owner_row_source(row)[0], row)

    assert (delivery.outcome, delivery.target, delivery.logical, delivery.room) == (
        "delivered", "local-root", "local-root", 1)
    [mail] = iter_mail_records(_mailbox_path(tmp_path, "local-root"))
    assert mail["work_reply"] is True
    [heard] = mail["owner_rows"]
    assert (heard["reply_to"]["letter_part"], heard["reply_to"]["work_task_id"]) == ("answer", "helper-work")
    fact = peer.captured(heard["_owner_reply_target"])
    assert (fact["author"], fact["words"]) == ("Sample Peer", "Figures checked.")
    assert "Figures checked." in _quote_body(heard, "Host", root=tmp_path)
    assert not _mailbox_path(tmp_path, "helper-work").exists()

    # Drain the real addressed relay into the local root's input. A correct mailbox entry alone cannot prove this.
    reader = _root(tmp_path, metadata={"root_task_id": "local-root"}, owner_said=False)
    reader.task_id, reader.current_chat_id = "local-root", 1
    messages, _ = _drain(reader)
    visible = "\n".join(item["content"] for item in messages if isinstance(item.get("content"), str))
    assert visible.count("Figures checked.") == 1 and "Sample Peer" in visible
    assert "Please verify once more." in visible and card["text"] not in visible


def _readers(root, row, source):
    """The works that read one accepted Reply whose saved source is ``source``: the one it addressed (its corpus and a
    held row), a helper born with it in its inherited field and a work started with the carried corpus."""
    dialogue_store.append(root, "chat", row)
    address, live = owner_row_address(row), _root(root, metadata={}, owner_said=False)
    quote = owner_quote(root, {**row, "_owner_reply_target": source}, address=address)
    write_relay(root, live.task_id, relay_id=f"work-reply:{owner_row_source(row)[0]['row_sha256']}", note="",
                quotes=[quote], chat_id=1, teller_task_id="", canonical_root=root, work_reply=True)
    _drain(live)
    assert address in live._held_owner_messages and live._owner_directives
    helper = _root(root, metadata=governing_words_for_schedule(live), owner_said=False)
    started = _root(root, metadata={"objective_author": {"kind": "task", "task_id": live.task_id},
                                    "owner_corpus": carried_owner_corpus(live)}, owner_said=False)
    _initialize_owner_directives(started, [{"role": "user", "content": "Drafted work."}])
    return {"live": live, "helper": helper, "started": started}


def _opened(root, row, reference):
    """The direct turn one accepted Reply opens, its target as the supervisor hands it over."""
    turn = _root(root, metadata={"origin_message_ref": owner_row_source(row)[0], "reply_reference": reference},
                 owner_said=False)
    turn.task_id, turn.current_chat_id = "main-turn", 1
    _initialize_owner_directives(turn, [{"role": "user", "content": row["text"]}])
    return turn


def _replied(rows):
    """What the one row of my human's words among ``rows`` answers."""
    [found] = [row for row in rows if row.get("content") == "Check this."]
    return found["reply_to"]


def _host_evidence(prompt):
    """The JSON a check prompt gives as the host's evidence."""
    return prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0]


def test_a_long_letter_part_stands_once_in_the_json_of_safety_and_main(tmp_path, monkeypatch, healthy_main):
    """90,002 Chinese characters fit one check, indented and compact, wherever the row stands; the stored rows keep the
    acceptance capture that binds them to the part. (Sizes and flags are compared, so a failure prints no long text.)"""
    monkeypatch.setattr("ouroboros.place_projection.letter_words", lambda *_a: LONG)
    card = _card(tmp_path, state="done", reply="given", answer=None, answer_chars=len(LONG), to="Sample Peer")
    row, delivered = _accepted(tmp_path, card, "answer", "Check this.", "2026-12-21T10:12:00+00:00")
    readers = _readers(tmp_path, row, captured_selection(tmp_path, row, delivered))
    for name, ctx in readers.items():
        built = {}
        full = safety._build_check_prompt("run_command", {"cmd": ["echo", "test"]}, [], ctx=ctx, evidence=built,
                                          configured_secrets=())
        # The real budget takes the first, indented form; one byte less than that form takes the compact one.
        for budget, indented in ((safety._SAFETY_BUNDLE_BYTE_BUDGET, True), (len(full.encode()) - 1, False)):
            prompt, held = fit_check_prompt(built["render"], built["capture"], budget, start=full)
            assert held is None, (name, indented)
            evidence = _host_evidence(prompt)
            assert (prompt.count(LONG), "\n " in evidence) == (1, indented), name
            shown = _replied(json.loads(evidence)["occasion"]["sources"])
            assert (shown["letter_part"], shown["author"], shown["source_available"], len(shown["text"])) == (
                "answer", "Sample Peer", True, len(LONG)), (name, indented)
            assert not shown.keys() & {peer.CAPTURE, peer.CORPUS_REFERENCE}, (name, indented)
        kept = _replied(item for item, _ids in safety_owner_ids(ctx, with_rows=True))
        assert peer.captured({**kept, "ref": kept["address"]})["words"].count(LONG) == 1, name

    task = {"id": "started", "metadata": readers["started"].task_metadata}
    before = copy.deepcopy(task)
    authority = project_main_task_authority(task)
    assert json.dumps(authority, ensure_ascii=False).count(LONG) == 1
    same = _replied(authority["task_owner_words"]["rows"]) == _replied(safety_sources(readers["started"]))
    unchanged = task == before
    assert same and unchanged
    [stored] = task["metadata"]["owner_corpus"]
    assert peer.captured(stored["reply_to"])["words"].count(LONG) == 1


@pytest.mark.parametrize(("kept", "answer", "available"), [
    ("capture", "Noted.", True), ("capture", "", True), ("none", "Noted.", False), ("another part", "Noted.", False),
], ids=["given", "given-empty", "no-capture", "capture-of-another-part"])
def test_safety_and_main_tell_a_given_empty_reply_from_an_unavailable_source(
        tmp_path, monkeypatch, healthy_main, kept, answer, available):
    card = _card(tmp_path, state="done", reply="given", answer=answer, to="Sample Peer")
    row, delivered = _accepted(tmp_path, card, "answer", "Check this.", "2026-12-21T10:12:00+00:00")
    source = captured_selection(tmp_path, row, delivered)
    if kept == "none":
        source = peer.target(None, row["reply_to"])
    elif kept == "another part":
        key = source["address"].replace("letter:answer:", "letter:letter:", 1)
        source = {**source, peer.CAPTURE: {**source[peer.CAPTURE], "key": key}}
    monkeypatch.setattr(peer, "resolve_row", lambda *_a, **_k: (None, {}))  # the card cannot be read again
    readers = _readers(tmp_path, row, source)
    shown = {name: _replied(safety_sources(ctx)) for name, ctx in readers.items()}
    task = {"id": "started", "metadata": readers["started"].task_metadata}
    shown["main"] = _replied(project_main_task_authority(task)["task_owner_words"]["rows"])
    expected = {"address": row["reply_to"]["address"], "letter_part": "answer", "author": "Sample Peer",
                "text": answer if available else "", "source_available": available}
    for name, reply in shown.items():
        assert {key: reply.get(key) for key in expected} == expected, name
        assert not reply.keys() & {peer.CAPTURE, peer.CORPUS_REFERENCE}, name


def test_a_reply_on_an_ordinary_message_passes_as_it_is():
    ordinary = {"content": "Yes.", "reply_to": {"address": "row:1@2026-12-21T10:00:00+00:00#0123456789ab",
                                               "author": "Ouroboros", "text": "Ready?"}}
    assert peer.with_letter_once(ordinary) is ordinary


# 5,389 characters: past the 4,096 a Safety return copies whole, so it shows their first and last ones.
REPORT = "\n".join(f"Station {number}: the lantern count was checked twice." for number in range(110))
OWN_WORDS = "memory_read(owner_words=true)"


def _long_answer(root, room=1):
    """A card whose final answer is ``REPORT`` and my human's accepted Reply on it: the card, the saved row and the
    door's delivery."""
    card = _card(root, roles={"chat_id": room}, state="done", reply="given", answer=REPORT, to="Sample Peer")
    return card, *_accepted(root, card, "answer", "Check this.", "2026-12-21T10:12:00+00:00", room=room)


def _masked_bundle(ctx):
    """What one Safety reading of ``ctx`` was sent, masked as a flagged reading's return takes it."""
    built = {}
    safety._build_check_prompt("run_command", {"cmd": ["echo", "test"]}, [], ctx=ctx, evidence=built,
                               configured_secrets=())
    return safety._redact_secrets_in_arguments(built["capture"][1], configured_secrets=())


def _letter_reader(bundle, ctx, key):
    """What a return names for the excerpted part ``key``, the same in its copy and among the sources to compare."""
    returned = returned_sources(bundle, ctx=ctx)
    opening = f"[reply target written by Sample Peer at {key}, {len(REPORT):,} chars"
    [label] = [line for line in returned["copy"].splitlines() if line.startswith(opening)]
    reader = label.removesuffix("]").rsplit(" chars shown; ", 1)[1]
    assert f"reply target {key} ({reader.removeprefix('whole: ')})" in returned["refs"]
    return reader


def test_a_safety_return_names_the_owner_words_read_that_prints_a_long_letter_part(tmp_path, monkeypatch, healthy_main):
    """A letter part's key is no history address: its one reader is this work's own words, named from what the work
    holds by value. Naming it reads no card and no letter; the named call then prints the part whole."""
    _, row, delivered = _long_answer(tmp_path)
    key = row["reply_to"]["address"]
    works = {**_readers(tmp_path, row, captured_selection(tmp_path, row, delivered)),
             "opened": _opened(tmp_path, row, delivery_reply(row["reply_to"], delivered))}

    def no_read(*_args, **_kwargs):
        pytest.fail("a return reads no letter part")

    for name, ctx in works.items():
        bundle = _masked_bundle(ctx)
        with monkeypatch.context() as sealed:
            sealed.setattr(peer, "resolve_row", no_read)
            sealed.setattr("ouroboros.place_projection.letter_words", no_read)
            assert _letter_reader(bundle, ctx, key) == f"whole: {OWN_WORDS}", name
        assert quoted_letter(REPORT) in _memory_read(ctx, owner_words=True), name


def _presence(*bindings):
    """A Presence contract that grants memory_read alone, with the arguments its host fills in (``bindings``)."""
    return {"capability_ceiling": presence_ceiling_payload(PresenceCapabilityCeiling(
        skill_name="sample", skill_content_hash="a" * 64, profile_fingerprint="b" * 64, state_fingerprint="c" * 64,
        selection_fingerprint="d" * 64, model_slot="main", inline_max_rounds=4,
        tool_grants=(PresenceToolGrant("memory_read", bindings),), resource_grants=(), digest="e" * 64))}


def test_a_safety_return_offers_no_owner_words_read_to_a_work_that_may_not_make_it(tmp_path, monkeypatch, healthy_main):
    """The part stands whole among the words this work holds, yet the call is named only while its grant lets it be made
    exactly as written; a grant that cannot be read proves nothing for a letter part."""
    _, row, delivered = _long_answer(tmp_path)
    key = row["reply_to"]["address"]
    ctx = _readers(tmp_path, row, captured_selection(tmp_path, row, delivered))["live"]
    bundle, contract = _masked_bundle(ctx), ctx.task_contract

    def unreadable(*_args, **_kwargs):
        raise StoreBusy("test", reason="contention")

    room = PresenceArgumentBinding(("room_id",), "static", static_value="7")
    for name, holder, fact, value, expected in (
            ("presence", ctx, "task_contract", _presence(), f"whole: {OWN_WORDS}"),
            ("presence bound to a room", ctx, "task_contract", _presence(room), NO_READER),
            ("disabled tool", ctx, "task_contract", {**contract, "disabled_tools": ["memory_read"]}, NO_READER),
            ("external session", ctx, "held_reader_unavailable", held_notes.EXTERNAL_READER, NO_READER),
            ("late letter turn", ctx, "_late_report_ref", "late-letter", NO_READER),
            ("unreadable grant", held_notes, "tool_restriction", unreadable, NO_READER)):
        with monkeypatch.context() as limited:
            limited.setattr(holder, fact, value, raising=False)
            assert _letter_reader(bundle, ctx, key) == expected, name
    assert _letter_reader(bundle, ctx, key) == f"whole: {OWN_WORDS}"


def test_a_safety_return_names_the_owner_words_read_exactly_where_it_prints_the_part(tmp_path, healthy_main):
    """Another work compares the same reading: the call is named only where its own words hold that exact part's accepted
    source, so a row held as context counts and another part, a bare locator or another part's capture does not."""
    card, row, delivered = _long_answer(tmp_path)
    key = row["reply_to"]["address"]
    source = captured_selection(tmp_path, row, delivered)
    bundle = _masked_bundle(_readers(tmp_path, row, source)["live"])
    letter, other_part = _accepted(tmp_path, card, "letter", "Check this.", "2026-12-21T10:13:00+00:00")
    moved = {**source[peer.CAPTURE], "key": letter["reply_to"]["address"]}
    for name, held, target, printed in (
            ("context", {**row, "carried": {"went_to": "another-work"}}, source, True),
            ("nothing", None, None, False),
            ("another part", letter, captured_selection(tmp_path, letter, other_part), False),
            ("no capture", row, peer.target(None, row["reply_to"]), False),
            ("another part's capture", row, {**source, peer.CAPTURE: moved}, False)):
        other = _root(tmp_path, metadata={}, owner_said=False)
        other._held_owner_messages = {owner_row_address(held): {**held, "_owner_reply_target": target}} if held else {}
        assert _letter_reader(bundle, other, key) == (f"whole: {OWN_WORDS}" if printed else NO_READER), name
        assert (quoted_letter(REPORT) in _memory_read(other, owner_words=True)) is printed, name


def test_a_flat_list_names_the_part_a_later_reply_answers_again(tmp_path, healthy_main):
    """Replies to a question, to its answer and to that question again: each part's words stand once, so the last Reply
    names the part it answers by its locator."""
    card = _card(tmp_path, state="needs_input", to="Sample Peer",
                 question={"question_id": "sample-question", "text": "Which month?"},
                 answered={"question_id": "sample-question", "text": "November."})
    ctx, said = _root(tmp_path, metadata={}, owner_said=False), {}
    for minute, part, words in ((12, "question", "Ask for the figures."), (13, "answered", "Say why."),
                                (14, "question", "And the year?")):
        row, delivered = _accepted(tmp_path, card, part, words, f"2026-12-21T10:{minute}:00+00:00")
        row["client_message_id"] = f"reply-{minute}"
        row["_owner_reply_target"] = captured_selection(tmp_path, row, delivered)
        said[owner_row_address(row)] = row
    ctx._held_owner_messages = said
    from ouroboros.owner_relay import words_unseen_in

    named = f"And the year?\n[Local Reply to {peer.locator(row['reply_to'])}]"
    assert named in owner_words.words_block(words_unseen_in(ctx, "")[-1])
    for text in (_memory_read(ctx, owner_words=True), owner_words.owner_words_text(ctx, audience="plan"),
                 owner_words.owner_words_text(ctx, audience="reviewer")):
        assert [text.count(item["text"]) for item in said.values()] == [1, 1, 1]
        assert [text.count(quoted_letter(words)) for words in ("Which month?", "November.")] == [1, 1]
        assert text.count("[Local Reply to ") == 1 and named in text


def test_a_projects_words_leave_long_reply_targets_unread(tmp_path, monkeypatch, healthy_main):
    """A Project's earlier words name what they answer and print none of it, so only a selected passage's source is read
    (the citation beside the words names its author); the same work's owner words still hold every target whole."""
    project = create_project(tmp_path, "letter-room", name="Letter Room")
    room = int(project["chat_id"])
    bind_task_to_project(tmp_path, "root", project["id"], origin={"absent": "system"})
    card, answer, _ = _long_answer(tmp_path, room)
    dialogue_store.append(tmp_path, "chat", answer)
    targets, at = {answer["reply_to"]["address"]: REPORT}, "2026-12-21T10:{}:00+00:00".format
    for minute, name, excerpt in ((13, "message", {}), (15, "passage", {"reply_excerpt": {
            "text": "The passage begins here.", "start_utf16": 0}})):
        said = dialogue_store.append(tmp_path, "chat", {
            "ts": at(minute), "direction": "out", "chat_id": room, "client_message_id": f"said-{name}",
            "text": f"The {name} begins here." + f" A long {name}." * 400}).row
        address = chat_chain.format_address(chat_chain.row_address(said))
        targets[address] = said["text"]
        reply = stored_reply(ingress_reply(tmp_path, {"reply_to": address, **excerpt}, web_chat_id=room))
        dialogue_store.append(tmp_path, "chat", {
            "ts": at(minute + 1), "direction": "in", "source": "web", "chat_id": room, "text": "Check this too.",
            "client_message_id": f"reply-{name}", "reply_to": reply})
    read, resolve_row, live_words = [], chat_chain.resolve_row, owner_words._live_words

    def resolve(root, address, **kwargs):
        read.append((address if isinstance(address, dict) else chat_chain.parse_address(address))["ts"])
        return resolve_row(root, address, **kwargs)

    with monkeypatch.context() as spied:
        spied.setattr(chat_chain, "resolve_row", resolve)
        spied.setattr(peer, "resolve_row", resolve)
        rows = owner_words.project_words(tmp_path, room)
        assert read == [at(15)]  # neither the letter part nor the whole message
        spied.setattr(owner_words, "_live_words",
                      lambda *args, **kwargs: live_words(*args, **{**kwargs, "targets": True}))
        assert owner_words.project_words(tmp_path, room) == rows  # the same rows with every target read
        assert set(read) == {card["ts"], at(13), at(15)}
    assert [row["ref"] for row in rows] == [f"chat {room} / reply-{name}" for name in ("answer", "message", "passage")]
    lines = [row["line"] for row in rows]
    assert ["Sender-selected passage of " in line for line in lines] == [False, False, True]
    named = f"[Local Reply to {peer.locator(answer['reply_to'])}]"  # by its key alone: the spies above saw no letter read
    assert [named in line for line in lines] == [True, False, False]
    assert not any(words in line for line in lines for words in ("Station 7:", " A long message.", " A long passage."))
    held, _, gaps = owner_words.work_words(_root(tmp_path, metadata={}, owner_said=False))
    assert {row["ref"]: row["text"] for row in held if row["source"] == owner_words.REPLY_TARGET} == targets
    assert not gaps


# A room's history previews a reply by its first line, so ``MARK`` stands only where the whole part stands.
MARK = "End-of-answer-7f3a"
ANSWER = "Figures checked.\n" + "x" * 200 + "\n" + MARK


def _drafted_from_reply(root, monkeypatch, *, answer=ANSWER, later=(), source_read=True):
    """The work a turn starts from my human's Reply on a card's final answer, as the supervisor admits it: the real
    door's Reply, that turn's own corpus, ``start_task``'s projection of it and the origin the promotion stamps, so
    the carried opening matches ``task_authority_origin`` by its row. ``later``: their next messages in that turn,
    each replying to the same part."""
    card = _card(root, state="done", reply="given", answer=answer, to="Sample Peer")
    row, delivered = _accepted(root, card, "answer", "Check this.", "2026-12-21T10:12:00+00:00")
    dialogue_store.append(root, "chat", row)
    ref = owner_row_source(row)[0]
    if source_read:
        reference = delivery_reply(row["reply_to"], delivered)
    else:  # no capture rides and the card cannot be read again
        reference = row["reply_to"]
        monkeypatch.setattr(peer, "resolve_row", lambda *_a, **_k: (None, {}))
    turn = _opened(root, row, reference)
    for number, words in enumerate(later):
        _record_owner_directive(turn, source="owner_mailbox", content=words, msg_id=f"mail-later-{number}",
                                reply_to=turn._owner_directives[0]["reply_to"])
    event = {"source_ref": ref, "source_text": row["text"]}
    _attach_drafted_objective(turn, event)
    return {"id": "drafted", "type": "task", "chat_id": 1, "delegation_role": "root", "root_task_id": "drafted",
            "text": "Look at the figures.", "origin_message_ref": ref, "origin_message_text": row["text"],
            "metadata": {"objective_author": event["objective_author"], "owner_corpus": event["owner_corpus"]}}


@pytest.mark.parametrize("answer", [ANSWER, ""], ids=["given", "given-empty"])
@pytest.mark.parametrize("later", [(), ("And check December.",), ("And check December.", "And who checked them?")],
                         ids=["alone", "beside-a-later-reply", "beside-two-later-replies"])
def test_a_drafted_start_keeps_the_letter_part_its_folded_opening_replied_to(
        tmp_path, monkeypatch, healthy_main, answer, later):
    task = _drafted_from_reply(tmp_path, monkeypatch, answer=answer, later=later)
    before = copy.deepcopy(task)
    projection = project_main_task_authority(task)
    origin = projection["task_authority_origin"]
    reply = origin["reply_to"]
    assert origin["text"] == "Check this."
    assert (reply["letter_part"], reply["author"], reply["source_available"]) == ("answer", "Sample Peer", True)
    assert "not the owner's words" in reply["rule"]
    shown = json.dumps(projection, ensure_ascii=False)
    assert shown.count("Check this.") == 1 and shown.count(MARK) == (1 if answer else 0)
    assert peer.CAPTURE not in shown and peer.CORPUS_REFERENCE not in shown
    assert ("task_owner_words" in projection) == bool(later)
    rows = projection["task_owner_words"]["rows"] if later else []
    assert [row["content"] for row in rows] == list(later)
    first, *again = [*(row["reply_to"] for row in rows), reply]  # the origin names the words a row beside it gives
    assert first["text"] == answer
    for named in again:
        assert [named[key] for key in ("address", "author", "source_available")] == [
            first[key] for key in ("address", "author", "source_available")]
        assert named["text"]["representation"] == "task_owner_words" if answer else named["text"] == ""
    assert task == before


def test_a_drafted_start_says_when_the_replied_letter_part_was_not_read(tmp_path, monkeypatch, healthy_main):
    task = _drafted_from_reply(tmp_path, monkeypatch, source_read=False)
    reply = project_main_task_authority(task)["task_authority_origin"]["reply_to"]
    assert (reply["letter_part"], reply["author"], reply["source_available"], reply["text"]) == (
        "answer", "Sample Peer", False, "")


def test_main_gives_equal_words_of_another_part_and_an_unread_source_apart(tmp_path, healthy_main):
    """Only the same part under its author with the same words stands once. The card's letter and final answer say the
    same here and stay two sources; a Reply whose source was not kept still says so."""
    card = _card(tmp_path, state="done", reply="given", text="Noted.", answer="Noted.", to="Sample Peer")
    corpus = []
    for minute, part, kept in ((12, "letter", True), (13, "answer", True), (14, "letter", True), (15, "answer", False)):
        row, delivered = _accepted(tmp_path, card, part, f"Message {minute}.", f"2026-12-21T10:{minute}:00+00:00")
        source = captured_selection(tmp_path, row, delivered) if kept else peer.target(None, row["reply_to"])
        corpus.append({"source": "owner_mailbox", "content": row["text"], "msg_id": f"mail-{minute}", "reply_to": source})
    task = {"id": "started", "metadata": {"objective_author": {"kind": "task", "task_id": "main-turn"},
                                          "owner_corpus": corpus}}
    rows = project_main_task_authority(task)["task_owner_words"]["rows"]
    assert [row["content"] for row in rows] == [row["content"] for row in corpus]
    letter, answer, again, unread = [row["reply_to"] for row in rows]
    assert [(part["author"], part["text"]) for part in (letter, answer)] == [
        ("Ouroboros", "Noted."), ("Sample Peer", "Noted.")]
    assert again["address"] == letter["address"] and again["text"]["representation"] == "task_owner_words"
    assert (unread["address"], unread["source_available"], unread["text"]) == (answer["address"], False, "")


@pytest.mark.parametrize("schedule", [{}, {"schedule_id": "weekly"}], ids=["continue", "continue-of-a-scheduled-run"])
def test_a_continue_leaves_the_replied_part_to_its_own_input(tmp_path, monkeypatch, healthy_main, schedule):
    """A Continue's input prints its opening's source itself (``peer_letter_reply.continuation_source``), so its
    authority view does not print it again."""
    task = _drafted_from_reply(tmp_path, monkeypatch)
    task["metadata"].update(schedule, objective_author={"kind": "continuation"})
    assert "reply_to" not in project_main_task_authority(task)["task_authority_origin"]


@pytest.mark.parametrize("later", [(), ("And check December.", "And who checked them?")],
                         ids=["alone", "beside-two-later-replies"])
def test_a_drafted_starts_first_request_gives_the_replied_letter_part_once(tmp_path, monkeypatch, healthy_main, later):
    from ouroboros.agent import Env
    from ouroboros.context import build_llm_messages
    from ouroboros.memory import Memory
    from tests._doc_context import _make_env_and_memory

    task = _drafted_from_reply(tmp_path, monkeypatch, later=later)
    task["task_contract"] = build_task_contract(task)
    governance, _memory = _make_env_and_memory(tmp_path / "governance")
    env = Env(repo_dir=governance.repo_dir, drive_root=tmp_path, budget_drive_root=tmp_path)
    messages, _cap = build_llm_messages(env=env, memory=Memory(drive_root=tmp_path, repo_dir=env.repo_dir),
                                        task=copy.deepcopy(task))
    run = _root(tmp_path, metadata={**task["metadata"], "origin_message_ref": task["origin_message_ref"]},
                owner_said=False)
    run.task_id = "drafted"
    append_opening_reply(messages, run, _initialize_owner_directives(run, messages))  # as the loop starts a run
    sent = [block.get("text") if isinstance(block, dict) else block for message in messages
            for block in (message["content"] if isinstance(message["content"], list) else [message["content"]])]
    whole = "\n".join(text for text in sent if isinstance(text, str))
    assert whole.count(MARK) == 1 and all(words in whole for words in ("Check this.", *later))
