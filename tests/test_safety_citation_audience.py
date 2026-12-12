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


@pytest.mark.parametrize("received", [{"received": "2031-03-04T12:00:00+00:00"},
                                      {"ts": "received 2031-03-04T12:00:00+00:00"}])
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
