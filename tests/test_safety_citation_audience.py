"""Defensive tests for the bounded copy and card identity; no connectors or sends."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import places, safety, safety_records
from ouroboros.safety_evidence import SOURCE_AUTHORS
from ouroboros.tool_effects import BUILTIN
from tests._safety_fixtures import landing


def test_return_copy_keeps_the_calls_selected_passage_beside_newer_words():
    draft = "row:4@2031-03-04T09:00:00+00:00#123456789abc"
    selected_by = "row:4@2031-03-04T10:00:00+00:00#abcdef123456"

    def row(hour, msg_id, content, **fields):
        return {"source": "owner_mailbox", "mail_kind": "owner_text", "author": SOURCE_AUTHORS["owner_mailbox"],
                "ts": f"2031-03-04T{hour}:00:00+00:00", "msg_id": msg_id, "content": content, **fields}

    selected = {"address": draft, "author": "the draft author", "excerpt": {"start_utf16": 9, "text": "Use blue folders"}}
    target = {"address": draft, "author": "the draft author", "text": "ORIGINAL DRAFT " + "d" * 5000}
    copied = safety_records.returned_sources({"occasion": {"retained_host_sources": True, "sources": [
        row("10", selected_by, "This part", cited_by_this_call=True, reply_to=target, reply_citation=selected),
        row("11", "another-owner-row", "INTERVENING " + "x" * 4500, reply_to=target, reply_citation=selected),
        row("12", "new-owner-row", "Correction: put this on hold. " + "y" * 4500),
    ]}})
    text = copied["copy"]
    assert text.index("Correction: put this on hold.") < text.index('"Use blue folders"')
    assert text.count('"Use blue folders"') == 1
    assert f"written by the draft author; cited in {selected_by}" in text
    assert "the row this call cites; the part of that row they selected, citation only, not a new instruction" in text
    assert "INTERVENING" not in text and "ORIGINAL DRAFT" not in text
    assert "Not copied here: owner message another-owner-row" in text
    assert selected_by in copied["refs"]


def test_an_ordinary_return_keeps_their_newest_selected_passage_beside_newest_words_uncited():
    """The ordinary producer (``checked_call_evidence``: a citation only for a decision's basis) marks no row as this
    call's: the newest passage they selected still takes its room beside their newest words, never called cited."""
    from ouroboros.safety_evidence import checked_call_evidence, with_author

    def row(hour, msg_id, content, **fields):
        return {"source": "owner_mailbox", "mail_kind": "owner_text", "ts": f"2031-03-04T{hour}:00:00+00:00",
                "msg_id": msg_id, "content": content, **fields}

    draft = {"address": "row:4@2031-03-04T09:00:00+00:00#123456789abc", "author": "the draft author",
             "text": "ORIGINAL DRAFT " + "d" * 5000, "excerpt": {"start_utf16": 9, "text": "Use blue folders"}}
    ctx = SimpleNamespace(task_metadata={}, _owner_directives=[
        row("10", "selecting-row", "This part", reply_to=draft), row("11", "older-long-row", "INTERVENING " + "x" * 2100),
        row("12", "new-owner-row", "Correction: put this on hold. " + "y" * 4000)])
    rows, _target = checked_call_evidence(ctx, [], {})
    assert rows and not any(source.get("cited_by_this_call") for source in rows)
    text = safety_records.returned_sources({"occasion": {"retained_host_sources": True, "sources": [
        with_author(source, {}) for source in rows]}})["copy"]
    assert "Correction: put this on hold." in text and text.count('"Use blue folders"') == 1
    assert "the part of that row they selected, citation only, not a new instruction" in text
    assert "this call cites" not in text and "INTERVENING" not in text and "ORIGINAL DRAFT" not in text


def _said(msg_id, content, *, hour=None, source="owner_mailbox", **fields):
    """A fictional owner row as ``safety_evidence.with_author`` labels it; ``hour`` is a room-accepted time."""
    return {"source": source, "mail_kind": "owner_text", "author": SOURCE_AUTHORS.get(source, ""), "msg_id": msg_id,
            "content": content, **({"ts": f"2031-03-04T{hour}:00:00+00:00"} if hour else {}), **fields}


def _copy(*rows):
    return safety_records.returned_sources({"occasion": {"retained_host_sources": True, "sources": list(rows)}})["copy"]


def test_return_prefers_the_verified_source_clock_after_two_continues(tmp_path, monkeypatch):
    """The bounded copy follows source order even in two generations of helpers born after Continue."""
    from ouroboros import dialogue_store, owner_mailbox, owner_words
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import _member_identity, owner_row_identity
    from ouroboros.secret_masking import SELECTED_VALUE_MASK
    from ouroboros.task_custody import settle_task_mailbox
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._helper_owner_words_shared import _api_row, _child, _root, _schedule, _settings
    from tests._owner_continue_helpers import NONCE, _interrupted

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    predecessor = "clock-predecessor"
    _interrupted(tmp_path, task_id=predecessor, root_phase_checkpoint={}, child_ref_promotion={})
    mask = "fixture-value-to-mask"
    permission = "Use the first caption.".ljust(3200, "p")
    correction = f"Keep the revised caption in the draft. {mask} ".ljust(3200, "c")
    mail = [("old-caption", permission, "10", "15"), ("revised-caption", correction, "12", "13")]

    def stamp(hour):
        return f"2031-03-04T{hour}:00:00+00:00"

    captured = []
    for msg_id, words, written, _ in mail:
        source = dialogue_store.append(tmp_path, "chat", {
            "direction": "in", "source": "web", "chat_id": 7, "client_message_id": msg_id + "-chat",
            "text": words, "ts": stamp(written),
        }).row
        address = owner_row_identity(source)
        captured.append({"source": "owner_mailbox", "content": words, "msg_id": msg_id, "chat_id": "7",
                         "client_message_id": source["client_message_id"], "row_sha256": address["row_sha256"],
                         "ts": source["ts"]})
    for msg_id, words, _, received in reversed(mail):
        with monkeypatch.context() as clock:
            clock.setattr(owner_mailbox, "utc_now_iso", lambda: stamp(received))
            assert owner_mailbox.write_owner_message(tmp_path, words, predecessor, msg_id=msg_id)
        assert owner_mailbox.acknowledge_transcript_entry(tmp_path, predecessor, {"msg_id": msg_id})
    assert settle_task_mailbox(tmp_path, predecessor, tmp_path)
    write_task_result(tmp_path, predecessor, "cancelled", review_evidence={"task_inputs": {
        "version": 1, "owner_requirements_and_decisions": captured, "unavailable_sections": []}})

    def assert_return(ctx, id_prefix=""):
        evidence = {}
        safety._build_check_prompt("run_command", {"cmd": ["echo", "caption"]}, ctx=ctx, evidence=evidence,
                                   configured_secrets=(mask,))
        masked = safety._redact_secrets_in_arguments(evidence["capture"][1], configured_secrets=(mask,))
        sources = {row.get("msg_id"): row for row in masked["occasion"]["sources"]}
        shown, _, omitted = safety_records.returned_sources(masked, ctx=ctx)["copy"].partition("\nNot copied here: ")
        assert correction.replace(mask, SELECTED_VALUE_MASK) in shown and id_prefix + "old-caption" in omitted
        assert f"source recorded {stamp('12')}; received {stamp('13')}" in shown
        assert mask not in shown and permission not in shown
        for msg_id, words, written, received in mail:
            recorded = sources[id_prefix + msg_id]
            assert recorded["ts"] == recorded["received"] == stamp(received)
            assert recorded["delivered"] == {"chat_id": "7", "ts": stamp(written)}
            assert recorded["content"] == words.replace(mask, SELECTED_VALUE_MASK)

    for hop in range(2):
        result = admit_continuation(predecessor, action_nonce=NONCE)
        assert result["ok"], result
        predecessor = result["successor_task_id"]
        [successor] = workers.PENDING
        ctx = _root(tmp_path, metadata=successor["metadata"], owner_said=False)
        ctx.task_id, ctx.current_chat_id = predecessor, successor["chat_id"]
        _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
        assert_return(ctx)
        if hop == 0:
            assert not workers.WORKERS
            assert workers.kill_workers(terminal_status="cancelled", result_reason="server shutdown",
                                        stop_source="server_shutdown")

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    for _hop in range(2):
        event, stored, payload = _schedule(ctx, objective="Review the caption draft")
        field = event["origin_metadata"][owner_words.FIELD]
        assert stored[owner_words.FIELD] == payload["metadata"][owner_words.FIELD] == field
        ctx = _child(tmp_path, payload)
        assert_return(ctx, id_prefix="msg ")
        handed = {row["ref"]: row for row in field}
        for msg_id, words, written, received in mail:
            row = handed["msg " + msg_id]
            assert row["ts"] == row["received"] == stamp(received) and row["text"] == words
            assert row["delivered"] == {"chat_id": "7", "ts": stamp(written)}
            assert "row_sha256" not in row  # the delivered copy's digest is not the mailbox row's identity
            legacy = {key: value for key, value in row.items() if key not in ("received", "delivered")}
            assert _member_identity(row) == _member_identity(legacy)


@pytest.mark.parametrize("clock, note, carried", [
    ({"ts": "2031-03-04T12:00:00+00:00"}, "", {}),
    ({"ts": "received 2031-03-04T12:00:00+00:00"}, "received 2031-03-04T12:00:00+00:00", {}),
    ({"received": "2031-03-04T12:00:00+00:00", "delivered": {"chat_id": "7", "ts": "[unavailable]"}},
     "received 2031-03-04T12:00:00+00:00", {"received": "2031-03-04T12:00:00+00:00"}),
    ({"ts": "2031-03-04T12:00:00+00:00", "received": "2031-03-04T12:00:00+00:00",
      "delivered": {"chat_id": "7", "ts": "2031-03-04T10:00:00+00:00", "client_message_id": "source-caption"}},
     "source recorded 2031-03-04T10:00:00+00:00; received 2031-03-04T12:00:00+00:00",
     {"received": "2031-03-04T12:00:00+00:00", "delivered": {"chat_id": "7", "ts": "2031-03-04T10:00:00+00:00"}}),
], ids=["source-only", "legacy-receipt-label", "receipt-without-source", "clock-is-not-source-identity"])
def test_inherited_owner_clock_projection_preserves_only_recorded_times(clock, note, carried):
    from ouroboros.owner_words import FIELD, safety_sources
    from ouroboros.safety_evidence import returned_source_clock

    ctx = SimpleNamespace(task_metadata={FIELD: [{
        "source": "owner_mailbox", "carrier": "ctx", "ref": "msg caption", "text": "Use the latest caption.",
        "mail_kind": "owner_text", **clock,
    }]}, _owner_directives=[])
    [row] = safety_sources(ctx)
    assert {key: row[key] for key in ("delivered", "received") if key in row} == carried
    assert row["msg_id"] == "msg caption" and row["mail_kind"] == "owner_text"
    assert returned_source_clock(row).note == note


@pytest.mark.parametrize("stamp_field", ["ts", "received", "continued"])
@pytest.mark.parametrize("accepted,carried,keeps", [
    ("10", True, "correction"), ("14", True, "card"), ("12", True, "correction"), (None, False, "correction"),
], ids=["delayed-older", "genuinely-newer", "tied", "missing-acceptance"])
def test_card_acceptance_orders_and_reserves_the_return_beside_the_cited_reply(accepted, carried, keeps, stamp_field):
    """The acted-on draft always keeps its space. A delayed card comment gets the other space only on its actual
    clock; delivery settles neither a tie nor a missing acceptance. A genuinely newer relayed comment still fits."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, answered_card_reply
    from ouroboros.safety_evidence import with_author

    address = "row:4@2031-03-04T08:30:00+00:00#123456789abc"
    draft = {"address": address, "author": "Ouroboros", "text": "DRAFT TO COMPARE ".ljust(4096, "d")}
    cited = _said("reply", "That draft", hour="09", cited_by_this_call=True, reply_to=draft)
    correction = _said("withdrawal", "Wait, do not send the draft. " + "w" * 1960, hour="12")
    card = answered_card_reply({"quiz_id": "museum-card", "question": "Send to the hall?", "options": ["Yes"],
                                "answered_index": 0}, "museum")
    stamp = "2031-03-04T15:00:00+00:00"
    written = "2031-03-04T14:30:00+00:00"
    times = ({"ts": stamp, "received": stamp, "delivered": {"chat_id": "4", "ts": written}}
             if stamp_field == "continued" else {stamp_field: stamp})
    acceptance = f"2031-03-04T{accepted}:00:00+00:00" if accepted else None
    answer = with_author(_said("card-comment", "On Saturday." + "a" * 1988, carried=carried,
                              quiz_id="museum-card", reply_to=card, **times,
                              **({ANSWER_ACCEPTED_AT: acceptance} if acceptance else {})), {})
    shown, _, omitted = _copy(cited, correction, answer).partition("\nNot copied here: ")
    assert draft["text"] in shown and "What the Reply this call cites answers has priority" in shown
    kept, other = (answer, correction) if keeps == "card" else (correction, answer)
    assert kept["content"] in shown and other["content"] not in shown and other["msg_id"] in omitted

    # Fit all source bodies to observe their order and labels independently of what was reserved above.
    full = _copy({**cited, "reply_to": {**draft, "text": "Short draft"}}, correction, answer)
    answer_time = f"answer accepted {acceptance}" if acceptance else "answer acceptance time unknown"
    shown_stamp = {"ts": f"source recorded {stamp}", "received": f"received {stamp}",
                   "continued": f"source recorded {written}; received {stamp}"}[stamp_field]
    assert f"{answer_time}; {shown_stamp}" in full
    assert ("a received time is when it reached the host, not when it was written" in full) is (stamp_field != "ts")
    if accepted == "12":
        assert "rows with the same time are in an unknown order" in full
    else:
        assert (full.index(answer["content"]) < full.index(correction["content"])) is (keeps == "card")
    assert ("then those without one in an unknown order" in full) is (accepted is None)


@pytest.mark.parametrize("other_current", [False, True], ids=["sole-current-comment", "current-withdrawal"])
def test_undated_card_comment_keeps_space_only_as_the_current_fallback(other_current):
    """Two large carried rows leave only 44 chars without priority for the current words."""
    from ouroboros.answer_facts import answered_card_reply
    from ouroboros.safety_evidence import with_author

    card = answered_card_reply({"quiz_id": "museum-card", "question": "Which gallery?", "options": ["West"],
                                "answered_index": 0}, "museum")
    answer = _said("card-comment", "Hold the west gallery invitations.".ljust(3000, "a"), hour="15",
                   quiz_id="museum-card", reply_to=card)  # legacy source time; no acceptance clock
    withdrawal = _said("withdrawal", "Hold all invitations.".ljust(3000, "w"), hour="13")
    newest = _said("carried-new", "Carried update.".ljust(3100, "n"), hour="12", carried=True)
    older = _said("carried-old", "Carried draft.".ljust(3000, "o"), hour="11", carried=True)
    rows = ([withdrawal] if other_current else []) + [answer, newest, older]
    shown, _, omitted = _copy(*(with_author(row, {}) for row in rows)).partition("\nNot copied here: ")
    assert newest["content"] in shown and older["msg_id"] in omitted
    if other_current:
        assert withdrawal["content"] in shown and answer["content"] not in shown and answer["msg_id"] in omitted
    else:
        assert shown.index(newest["content"]) < shown.index(answer["content"])
        assert "answer acceptance time unknown; source recorded 2031-03-04T15:00:00+00:00" in shown
        assert answer["msg_id"] not in omitted
    assert "then those without one in an unknown order" in shown


@pytest.mark.parametrize("received", [
    {"received": "2031-03-04T12:00:00+00:00"}, {"ts": "received 2031-03-04T12:00:00+00:00"},
    {"ts": "2031-03-04T12:00:00+00:00", "received": "2031-03-04T12:00:00+00:00"},
    {"ts": "2031-03-04T12:00:00+00:00", "received": "2031-03-04T12:00:00+00:00",
     "delivered": {"chat_id": "4", "ts": "[unavailable]"}},
], ids=["receipt-field", "receipt-labelled-ts", "legacy-continued-mail", "unreadable-source-time"])
@pytest.mark.parametrize("cited", [False, True])
def test_a_received_correction_keeps_its_room_beside_what_the_reply_answers(received, cited):
    """The draft a Reply answered (cited, or their one Reply) and a correction only the host's receipt dates keep their
    room; a newer service row or an older quote never takes it, each named by address instead, and the receipt time is
    never shown as when they wrote."""
    from ouroboros.answer_facts import answered_card_reply
    from ouroboros.owner_words import OWNER_PRESS

    draft = {"address": "row:4@2031-03-04T08:30:00+00:00#123456789abc", "author": "Ouroboros (task work)",
             "text": "DRAFT: invite to the west hall. " + "d" * 2900}
    label = "Blue " + "p" * 2000
    card = answered_card_reply({"quiz_id": "paper-card", "question": "Which paper?", "options": [label],
                                "answered_index": 0}, "fixture")
    fix = "Correction: the west hall, not the east one. " + "c" * 2400
    copy = _copy(_said("old-row", "OLD QUOTE " + "o" * 2000, hour="08"),
                 _said("send-row", "send it", hour="09", reply_to=draft, **({"cited_by_this_call": True} if cited else {})),
                 _said("fix-row", fix, **received), _said("press-row", "1. " + label, hour="13", source=OWNER_PRESS,
                                                          reply_to=card))
    shown, _, rest = copy.partition("\nNot copied here: ")
    assert f"[owner message fix-row, {len(fix):,} chars, received 2031-03-04T12:00:00+00:00]\n{fix}\n" in shown
    assert "(a received time is when it reached the host, not when it was written)" in shown and draft["text"] in shown
    assert "owner press press-row" in rest and card["address"] in rest
    assert "owner message old-row" in rest and "fix-row" not in rest
    assert "several rows" not in shown
    assert ("What the Reply this call cites answers has priority" in shown) is cited


@pytest.mark.parametrize("same_address", [False, True])
def test_uncited_reply_subjects_are_distinguished_by_address_not_words(same_address):
    def draft(tag):
        return {"address": f"row:4@2031-03-04T08:00:00+00:00#{tag * 12}", "author": "Ouroboros (task work)",
                "text": "A draft with the same words. " + "d" * 3000}
    copy = _copy(_said("send-a", "send A", hour="09", reply_to=draft("a")),
                 _said("send-b", "send B", hour="10", reply_to=draft("a" if same_address else "b")),
                 _said("fix", "Correction: hold both. " + "c" * 1000, hour="11"))
    shown, _, rest = copy.partition("\nNot copied here: ")
    assert ("They replied to several rows and this call cites none: none is copied first." in shown) is not same_address
    assert "this call cites answers" not in shown and "Correction: hold both." in shown
    if same_address:
        assert shown.count(f"[END reply target {draft('a')['address']}]") == 1
        assert not rest
        return
    left = [tag for tag in "ab" if f"[END reply target {draft(tag)['address']}]" not in shown]
    assert len(left) == 1 and draft(left[0])["address"] in rest, "the one left over is named by its address"


@pytest.mark.parametrize("current_time,carried_time", [("12", "12"), (None, "12"), ("12", None), (None, None)])
@pytest.mark.parametrize("selected", [False, True])
def test_carried_reply_does_not_crowd_out_the_current_draft_or_words(current_time, carried_time, selected):
    from ouroboros.owner_words import FIELD, REPLY_TARGET
    from ouroboros.safety_evidence import checked_call_evidence, with_author

    def at(hour):
        return f"2031-03-04T{hour}:00:00+00:00" if hour else ""

    draft = {"address": "row:4@2031-03-04T08:30:00+00:00#123456789abc", "author": "Ouroboros",
             "text": "CURRENT DRAFT " + "d" * 2900}
    if selected:
        draft["excerpt"] = {"start_utf16": 0, "text": "CURRENT DRAFT"}
    correction = "Current correction. " + "c" * 2400
    older = "Carried words. " + "o" * 3900
    carried = {"carrier": "held", "task_id": "previous", "ts": at(carried_time)}
    ctx = SimpleNamespace(task_metadata={FIELD: [
        {**carried, "source": "owner_mailbox", "mail_kind": "owner_text", "ref": "chat 4 / inherited", "text": older},
        {**carried, "source": REPLY_TARGET, "ref": "row:4@2031-03-03T08:30:00+00:00#321456789abc",
         "author": draft["author"], "text": "CARRIED DRAFT " + "b" * 3200},
    ]}, _owner_directives=[
        _said("reply", "Use this text", hour="09", reply_to=draft),
        _said("correction", correction, hour=current_time),
    ])
    rows, _ = checked_call_evidence(ctx, [], {})
    inherited = next(row for row in rows if row.get("carried"))
    assert inherited["content"] == older and inherited["reply_to"]["text"].startswith("CARRIED DRAFT")
    copy = _copy(*(with_author(row, {}) for row in rows))
    shown, _, rest = copy.partition("\nNot copied here: ")
    assert correction in shown and ('"CURRENT DRAFT"' if selected else draft["text"]) in shown
    assert older not in shown and "CARRIED DRAFT" not in shown and inherited["reply_to"]["address"] in rest
    assert "unknown order" in shown and "several rows" not in shown and "this call cites" not in shown


def test_explicit_citation_keeps_its_words_without_a_reply_target():
    annotated = "Cited source. " + "a" * 2900
    newest = "Newest note. " + "b" * 2900
    copy = _copy(_said("cited", annotated, hour="10", cited_by_this_call=True),
                 _said("intervening", "Intervening. " + "x" * 2400, hour="11"), _said("new", newest, hour="12"))
    shown, _, rest = copy.partition("\nNot copied here: ")
    assert annotated in shown and newest in shown and "the row this call cites" in shown
    assert "Intervening." not in shown and "owner message intervening" in rest


def _answers(subject, card) -> bool:
    """Whether my human's answered card holding ``card`` releases what ``subject()`` resolves."""
    answer = {"source": "owner_quiz_answer", "reply_to": {"address": "quiz fixture of task example", "text": card}}
    return bool(safety_records.owner_card_matches(None, subject, rows=[(answer, {"fixture"})]))


def _card_check(tmp_path, words="Doors open tomorrow."):
    """``subject(place)`` and ``matches(place, named, card)``: whether a card releases, holding ``named`` a line each
    before the words, or exactly ``card``."""
    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={})

    def subject(place):
        return lambda: safety._exit_subject(ctx, "place_reply", {"place_id": place.place_id, "text": words}, BUILTIN)

    def matches(target, named=(), card=None):
        return _answers(subject(target), "Send this?\n" + "".join(f"{line}\n" for line in named) + words
                        if card is None else card)
    return subject, matches


def _line(provider, account, conversation, place_id):
    """The place's card line (``landing``: its typed route and place, no label)."""
    return landing("Team", provider, account, conversation, place_id=place_id)[1]


@pytest.mark.parametrize("second_provider", ["service", "another-service"])
def test_card_keeps_the_registered_audience_separate(tmp_path, second_provider):
    subject, matches = _card_check(tmp_path)
    primary = places.connect_place(tmp_path, connector="connector-a", provider="service", account_id="A",
                                   conversation_id="C1", label="Team", place_id="team-a")
    first = [_line("service", "A", "C1", "team-a")]
    assert subject(primary)()[1] == first and first[0] in safety_records.card_holding(subject(primary)())
    assert matches(primary, first) and not matches(primary, ["Team", "C1 · account A"]), "a label and route are text"

    secondary = places.connect_place(tmp_path, connector="connector-b", provider=second_provider, account_id="A",
                                     conversation_id="C1", label="Team", place_id="team-a-more")
    second = [_line(second_provider, "A", "C1", "team-a-more")]
    assert subject(primary)()[1] == first and subject(secondary)()[1] == second, "one place's line never moves"
    assert matches(primary, first) and matches(secondary, second)
    assert not (matches(secondary, first) or matches(primary, second))
    subject, matches = _card_check(tmp_path, "Doors open tomorrow.\n" + first[0])
    assert matches(primary, first) and not matches(primary, ["Team", "C1 · account A"]), "the words name no audience"


def test_card_distinguishes_a_places_reply_transport_from_its_native_provider(tmp_path):
    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={})
    route = {"transport": "service-b", "account_id": "A", "conversation_id": "C1", "thread_id": ""}
    place = places.connect_place(tmp_path, connector="connector", provider="service-a", label="Team",
                                 account_id="A", conversation_id="C1", place_id="team")
    places._write(tmp_path, place.place_id, lambda current: replace(current, destination=route))
    args = {"place_id": place.place_id, "text": "The office is closed."}
    native = safety._exit_subject(ctx, "place_reply", args, BUILTIN)
    routed = safety._exit_subject(ctx, "place_reply", {**args, "destination": route}, BUILTIN)
    assert native[1] == [_line("service-a", "A", "C1", "team")]
    assert routed[1] == [_line("service-b", "A", "C1", "team")]
    blank = safety._exit_subject(ctx, "place_reply", {**args, "destination": {**route, "conversation_id": ""}}, BUILTIN)
    assert [type(line) for line in blank[1]] == [safety_records.UnboundAudience], "a route without its room is none"


def test_card_names_ids_holding_colons_by_their_typed_parts(tmp_path):
    """An account and room may hold ``:`` (their encoded key joins on it unescaped): the card's line is typed."""
    subject, matches = _card_check(tmp_path)
    place = places.connect_place(tmp_path, connector="connector", provider="service", account_id="@bot:host.example",
                                 conversation_id="!room:host.example", label="Team", place_id="m")
    line = _line("service", "@bot:host.example", "!room:host.example", "m")
    assert subject(place)()[1] == [line] and matches(place, [line])
    assert not matches(place, [_line("service", "@bot", "host.example:!room:host.example", "m")]), (
        "a split of the encoded key names another audience")


def test_an_account_level_place_is_named_by_its_sending_account(tmp_path):
    """A place naming no conversation, met by a call naming none, keeps a whole route: its provider and account."""
    subject, matches = _card_check(tmp_path)
    place = places.connect_place(tmp_path, connector="connector", provider="service", account_id="A", label="Team",
                                 place_id="team")
    line = _line("service", "A", "", "team")
    assert subject(place)()[1] == [line] and matches(place, [line]) and not matches(place, ["Team", "account A"])


def test_speech_key_tracks_typed_route_and_not_the_place_or_call_spelling(tmp_path):
    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={})
    place = places.connect_place(tmp_path, connector="connector", provider="service", account_id="A:west",
                                 conversation_id="hall", label="Team", place_id="team")
    alias = places.connect_place(tmp_path, connector="connector-alias", provider="service", account_id="A:west",
                                 conversation_id="hall", label="Museum", place_id="alias")
    args = {"place_id": place.place_id, "text": "The exhibit opens at noon."}
    route = {"transport": "service", "account_id": "A:west", "conversation_id": "hall", "thread_id": ""}

    def subject(**changes):
        return safety._exit_subject(ctx, "place_reply", {**args, **changes}, BUILTIN)

    native, explicit = subject(), subject(destination=route, request_id="another")
    other_place = subject(place_id=alias.place_id)
    assert native[1] == explicit[1] != other_place[1]  # card authority names the place too
    assert safety._words_key(native) == safety._words_key(explicit) == safety._words_key(other_place)
    for another in ({"account_id": "A", "conversation_id": "west:hall"}, {"thread_id": "0"},
                    {"transport": "another-service"}):
        different = subject(destination={**route, **another})
        assert native[1] != different[1]
        assert safety._words_key(native) != safety._words_key(different)


@pytest.mark.parametrize("account", ["*", ""])
def test_a_place_without_a_whole_route_earns_a_new_reading_never_a_release(tmp_path, account):
    """A broad or blank account scope names no sending identity: no card, however worded, answers for it."""
    subject, matches = _card_check(tmp_path)
    place = places.connect_place(tmp_path, connector="connector", provider="service", account_id=account,
                                 conversation_id="C1", label="Team", place_id="team")
    named = subject(place)()[1]
    assert named == [_line("service", account, "C1", "team") + " · no whole route"]
    assert isinstance(named[0], safety_records.UnboundAudience)
    assert not matches(place, named) and not matches(place, [named[0].removesuffix(" · no whole route")])
    assert "earns a new reading, never a release" in safety_records.card_holding(subject(place)())


@pytest.mark.parametrize("value", ['say "hi"', "back\\slash", "two\nlines", "Команда · 1", "a: b, c"])
def test_a_card_line_reads_back_as_exactly_its_typed_fields(value):
    """A route's card line is one printable ASCII line of canonical JSON: whatever a field holds, it reads back as
    exactly the route's fields and the place, and the same value in another field makes another line."""
    import json

    def line(**route):
        (only,) = safety_records.card_audiences({"place_id": "team", "routes": [
            {"provider": "service", "account_id": "A", "conversation_id": "", "thread_id": "", **route}]})
        return only

    room, thread = line(conversation_id=value), line(thread_id=value)
    assert room != thread and not isinstance(room, safety_records.UnboundAudience)
    assert room.startswith("Audience: {") and room.isascii() and room.isprintable()
    assert json.loads(room.removeprefix("Audience: ")) == {
        "provider": "service", "account_id": "A", "conversation_id": value, "thread_id": "", "place_id": "team"}


def test_a_card_counts_its_lines_whole_outside_the_words_held_once(tmp_path):
    """The words or exact call count only held once as whole lines. A place's line counts only whole, on a line of
    its own outside the words, in its present form; any other destination only outside the words too."""
    words = "Doors open tomorrow."
    subject, matches = _card_check(tmp_path, words)
    place = places.connect_place(tmp_path, connector="connector", provider="service", account_id="A",
                                 conversation_id="C1", label="Team", place_id="team")
    line = _line("service", "A", "C1", "team")
    assert matches(place, card=f"{words}\n{line}\n1. Send") and matches(place, card=f"Send this?\n{line}\n{words}")
    assert not matches(place, card=f"Send this to {line}?\n{words}"), "a line inside another names no place"
    assert not matches(place, card=f"{line} \n{words}"), "nor one that is not the whole line"
    assert not matches(place, card=f"{line}\n{words}\n{words}"), "words held twice are no one block"
    assert not matches(place, card=f'Audience: Team · provider service · C1 · account A · place "team"\n{words}')
    assert not matches(place, card=line.replace(', "thread_id": ""', "") + f"\n{words}"), "nor a partial line"
    said = "Hello C1, doors open."
    assert _answers(lambda: (said, ["C1"], False, ["C1"]), f"Send to:\nC1\n{said}")
    assert not _answers(lambda: (said, ["C1"], False, ["C1"]), f"Send to C1?\n{said}"), "a word in a line is text"
    assert not _answers(lambda: (said, ["C1"], False, ["C1"]), f"Send this?\n{said}"), "named only in the words"
    exact = safety._exact_call("place_reply", {"place_id": "team", "text": words})
    assert _answers(lambda: (exact, ["place_reply"], True, []), f"Run exactly this?\n{exact}")
    assert not _answers(lambda: (exact, ["place_reply"], True, []), f"{exact}\n{exact}")


def test_a_card_names_exactly_the_calls_addressees_by_their_typed_lines():
    """Every addressee is a typed line of its own: a similar spelling, a bare address, one more or one fewer names
    another composition and answers nothing."""
    said, team = "Doors open tomorrow.", _line("service", "A", "C1", "team")
    outsider = safety_records.card_recipient("outsider@example.test")

    def subject():
        return said, [team, outsider], False, [("service", "A", "C1", ""), "outsider@example.test"]
    assert _answers(subject, f"Send this?\n{outsider}\n{team}\n{said}")
    for named in ([team, safety_records.card_recipient("boss.outsider@example.test")], [team, "outsider@example.test"],
                  [team, outsider, safety_records.card_recipient("third@example.test")], [team]):
        assert not _answers(subject, "Send this?\n" + "".join(f"{line}\n" for line in named) + said), named
