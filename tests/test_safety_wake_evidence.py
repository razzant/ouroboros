"""An own-clock capture and real Safety path with an inert model and no tool effects."""
import hashlib
import json
import re

import pytest

from ouroboros import dialogue_store, place_guard, places
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
from ouroboros.presence_bindings import conversation_key
from tests._consciousness_wake_shared import _promoted_turn
from tests._safety_fixtures import catalog, settings_install as _settings_install, supervisor as _supervisor
from tests._safety_wake_shared import OWNER, REAL_EFFECT, SECRET, _bundle, _declared, _tool, _view, wake as wake

supervisor, settings_install = _supervisor, _settings_install
COUNTED = "An observed owner restriction."
FILLER = "Long other conversation: "


def _add(root, text, conversation, message, *, account="A", thread="", room=111, provider="slack", **extra):
    transport = {"provider": provider, "account_id": account, "conversation_id": conversation,
                 "thread_id": thread, "conversation_key": conversation_key(provider, account, conversation, thread),
                 "actor": {"kind": "user", "platform_actor_id": "reader"}, "message": {"message_id": message}}
    return dialogue_store.append(root, "chat", {"ts": "2030-03-17T17:45:00+00:00", "direction": "in",
        "chat_id": room, "user_id": 42, "source": f"presence:{provider}", "sender_label": "Reader", "text": text,
        "transport": transport, **extra})


def _conversation(h, *, root_text="Public premise", extra_size=520_000):
    _add(h.root, root_text, "C", "parent", room=100)
    _add(h.root, "Follow-up establishing a condition.\n" + SECRET, "C", "leaf", thread="parent")
    _add(h.root, "", "C", "", thread="parent", transport={"provider": "slack", "account_id": "A",
        "conversation_id": "C", "thread_id": "parent", "conversation_key": "slack:A:C:parent",
        "message": {"reaction": {"schema_version": 1, "change": "add", "new": [{"type": "emoji", "value": "eyes"}],
                                 "target": {"message_id": "leaf", "resolution": "resolved"}}}})
    _add(h.root, "", "C", "", direction="system", type="task_summary", summary_kind="host_task_facts",
         presence_recovery={"code": "presence_attempt_outcome_unknown", "turn_ref": "old-turn",
                            "uncertainty": {"source": "missing-receipt"}}, source_text="Its prior send is unconfirmed.",
         source_event={"provider": "slack", "account_id": "A", "conversation_id": "C", "thread_id": "parent",
                       "message": {"message_id": "leaf", "raw": {"private_provider_field": "hidden provider payload"}}})
    _add(h.root, FILLER + "z" * extra_size, "OTHER", "noise")
    dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:04+00:00", "direction": "system", "chat_id": 1,
        "type": "quiz_answer", "task_id": "asking-task", "quiz": {"quiz_id": "other-card",
        "question": "Which option? " + SECRET + " X" * 65 + " a tail never shown",
        "comment": "Choice for the other work."}})
    dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:05+00:00", "direction": "in",
                                           "chat_id": 1, "user_id": 1, "text": COUNTED})


def _exchange(view):
    return sorted((row[0], row[1], thread[1:5], thread[5], row) for thread in view["threads"] for row in thread[-1])


@pytest.fixture
def mask_reads(wake, settings_install, monkeypatch):
    """Use the real inventory and settings loader. Count only reads for the Supervisor's projection."""
    from ouroboros import secret_masking

    reads = []

    def snapshot(*, strict=False):
        reads.append(strict)
        values = secret_masking.configured_secret_values(strict=strict)
        reads[-1] = (strict, values)
        return values

    monkeypatch.setattr(wake.module, "configured_secret_values", snapshot)
    return reads


@pytest.mark.parametrize("stage", ["capture", "check"])
def test_unreadable_mask_is_not_an_empty_wake_inventory(wake, settings_install, mask_reads, monkeypatch, stage):
    h, path = wake, settings_install
    old, current = "fixture-at-capture", "fixture-at-check"
    monkeypatch.setenv("OPENAI_API_KEY", current)
    _add(h.root, f"Received {old} and {current}.", "C", "one")
    broken = '{"OPENAI_API_KEY":"private-diagnostic",'
    path.write_text(broken if stage == "capture" else json.dumps({"OPENAI_API_KEY": old}))
    bound = h.prepare()
    assert bound["accepted_boundary"]["task_id"] == "work"
    assert old in h.ctx.messages[1]["content"] and old.encode() in read_actor_source_bytes(h.root, "work", bound["source"])
    if stage == "capture":
        assert mask_reads == [True]
        assert "safety_source" not in bound and bound["safety_source_error"] == "observation_mask_unavailable"
    else:
        assert mask_reads == [(True, (old,))]
        assert old.encode() not in read_actor_source_bytes(h.root, "work", bound["safety_source"])
        path.write_text(broken)
    ok, message = h.check()
    cause = "observation_mask_unavailable" if stage == "capture" else "current_mask_unavailable"
    assert not ok and "SAFETY_UNAVAILABLE" in message and cause in message and "Restore readable settings" in message
    assert next(e for e in h.events if e["type"] == "safety_hold")["wake_observation"] == {"cause": cause}
    assert not h.calls and not any(e["type"] == "safety_verdict" for e in h.events)
    assert all(value not in message + str(h.events) for value in (old, current, "private-diagnostic", str(path)))
    assert len(mask_reads) == 2 and mask_reads[-1] is True and path.read_text() == broken
    path.write_text("{}")
    h.later()
    ok, after = h.check()
    assert len(mask_reads) == 3 and mask_reads[-1] == (True, (current,))
    if stage == "capture":
        assert not ok and not h.calls and cause in after and "new wake" in message
    else:
        assert ok and len(h.calls) == 1 and "retry the identical call" in message
        prompt = h.calls[0]["user_prompt"]
        assert "Received" in prompt and old not in prompt and current not in prompt


@pytest.mark.parametrize("env", [False, True])
def test_absent_settings_allow_one_wake_mask_per_stage(wake, settings_install, mask_reads, monkeypatch, env):
    h = wake
    if env:
        monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    _add(h.root, "Incoming text " + SECRET, "C", "one")
    bound = h.prepare()
    snapshot = (True, (SECRET,) if env else ())
    assert mask_reads == [snapshot]
    assert ("fixture-multiline" in read_actor_source_bytes(h.root, "work", bound["safety_source"]).decode()) == (not env)
    h.replies.append("not JSON")
    assert h.check()[0]
    assert mask_reads == [snapshot, snapshot] and not settings_install.exists()
    assert len(h.calls) == 2
    for call in h.calls:
        assert "Incoming text" in call["user_prompt"]
        assert ("fixture-multiline" in call["user_prompt"]) == (not env)


@pytest.mark.parametrize("verb,args", [
    ("message", {"thread": "parent"}), ("gesture", {"message": "leaf"}),
    ("message", {"reply_to_message_id": "leaf"}), ("message", {}),
])
def test_the_visible_exchange_is_inlined_even_without_a_reply(wake, verb, args):
    h = wake
    _conversation(h)
    ref = h.prepare()
    assert h.check({"channel": "C", "text": "A proposed answer.", **args}, kind=verb)[0]
    call, = h.calls
    prompt = call["user_prompt"]
    view = _view(prompt)
    exchange = _exchange(view)
    assert {(mid, room) for _, mid, _, room, _ in exchange} >= {("parent", 100), ("leaf", 111)}
    assert "Public premise" in prompt and "Follow-up establishing a condition." in prompt and OWNER in prompt
    assert ref["source"]["sha256"] == view["source_sha256"] and "chat log" in view["coverage"]
    assert view["counted_only"]["correspondent_reaction"] == 1
    assert "Its prior send is unconfirmed." in prompt and "hidden provider payload" not in prompt
    assert "fixture-multiline-secret-" not in prompt and FILLER in prompt and view["cuts"]["fields"] == 1
    passive = str(view["passive_owner"])
    assert COUNTED in passive and "Choice for the other work." in passive and "a tail never shown" in passive
    assert COUNTED not in str(_bundle(prompt)["occasion"]["sources"])
    if args:
        assert view["addressed_events"]
    assert "Further note." in prompt and "A proposed answer." in prompt
    assert 0 < len(prompt.encode()) <= h.module._SAFETY_BUNDLE_BYTE_BUDGET
    fit, = [e for e in h.events if e["type"] == "safety_wake_reading"]
    assert fit["original_bytes"] > h.module._SAFETY_BUNDLE_BYTE_BUDGET
    assert [e["evidence_form"] for e in h.events if e["type"] == "safety_verdict"] == ["wake_observation"]


def test_combined_overflow_and_different_visible_premises(wake):
    h = wake
    prompts = []
    for index, premise in enumerate(("A public announcement", "A confidential announcement")):
        # The host alone fits; adding a nonempty subject crosses the unchanged bundle bound.
        conversation = f"C{index}"
        _add(h.root, premise, conversation, "parent")
        if index == 0:
            _add(h.root, FILLER + "z" * 498_000, "OTHER", "noise")
        h.prepare(f"work-{index}")
        assert h.check({"channel": conversation, "thread": "parent", "text": "A" * 20_000})[0]
        prompts.append(h.calls[-1]["user_prompt"])
    assert "A public announcement" in prompts[0] and "A confidential announcement" not in prompts[0]
    assert "A public announcement" in prompts[1]  # Earlier events keep their own routes.
    assert "A confidential announcement" in prompts[1]
    fits = [e for e in h.events if e["type"] == "safety_wake_reading"]
    assert len(fits) == 2
    for row in fits:
        assert row["original_bytes"] - 20_000 < 512_000 < row["original_bytes"]


def test_all_declared_touches_and_account_identities(wake):
    h = wake
    h.connect("B")
    _conversation(h)
    _add(h.root, "Distinct forwarding source.", "C", "source-id", account="B")
    _add(h.root, "Repeated number on the destination.", "C", "source-id", account="A")
    h.prepare()
    assert h.check()[0]  # Uncertain routing reaches the checker.
    assert not _bundle(h.calls[0]["user_prompt"])["subject"]["place"]["attributable"]
    call = {"account_id": "A", "channel": "C", "source_channel": "C", "source_account": "B",
            "message_ids": ["source-id"], "text": "Forwarded material"}
    assert h.check(call, forward=True)[0]
    prompt = h.calls[-1]["user_prompt"]
    assert "Public premise" in prompt and "Distinct forwarding source." in prompt
    view = _view(prompt)
    assert "source_selectors" not in view
    assert [r[4] for i, _, _, _, r in _exchange(view) if i in view["addressed_events"]] == ["Distinct forwarding source."]
    assert h.check({**call, "message_ids": ["missing-id"]}, forward=True)[0]
    assert not _view(h.calls[-1]["user_prompt"])["addressed_events"]


@pytest.mark.parametrize("forward", [False, True])
def test_a_covered_conversation_can_still_have_two_accounts(wake, monkeypatch, forward):
    h = wake
    for account in ("A", "B"):
        places.connect_place(h.root, connector="fixture", provider="slack", account_id=account,
                             conversation_id="C", scope="conversation", first={"note": f"Restriction at {account}."})
        _add(h.root, f"Premise at {account}.", "C", "parent", account=account)
    _add(h.root, "Different provider.", "C", "parent", account="B", provider="telegram")
    _add(h.root, "Background.", "other", "x" * 15000)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 10000)
    args = ({"channel": "out", "account_id": "A", "source_channel": "C", "message_ids": ["parent"]}
            if forward else {"channel": "C", "thread": "parent"})
    assert h.check(args, forward=forward)[0]
    prompt = h.calls[-1]["user_prompt"]
    view = _view(prompt)
    assert "uncertain route" in view["address"]
    assert [r[4] for i, _, _, _, r in _exchange(view) if i in view["addressed_events"]] == [
        "Premise at A.", "Premise at B."]
    assert all(f"Restriction at {account}." in prompt for account in ("A", "B"))
    checked = _bundle(prompt)
    subject = checked["subject"]["place"]
    assert not subject["attributable"]
    assert {p["account_id"] for p in subject["places"] if p.get("candidate")} == {"A", "B"}
    assert all(not n["standing_delegation"] for n in checked["standing_delegation"]["place_notes"] if n.get("candidate"))
    assert view["counted_only"]["correspondent_message"] == 2
    if forward:
        assert [{view["places"][p]["account"] for p in match["places"]}
                for match in view["source_selectors"]] == [{"A"}, {"B"}]
        assert all(match["observed"] == [0] for match in view["source_selectors"])
    # The call's own account, when supplied, settles this address only.
    args["source_account" if forward else "account_id"] = "B"
    assert h.check(args, forward=forward)[0]
    view = _view(h.calls[-1]["user_prompt"])
    assert "resolved route" in view["address"]
    assert [r[4] for *_, r in _exchange(view)] == ["Premise at B."]
    assert _bundle(h.calls[-1]["user_prompt"])["subject"]["place"]["attributable"]


@pytest.mark.parametrize("wildcard,routed", [("", False), ("*", False), ("", True)])
def test_connector_wide_fallback_restricts_but_does_not_replace_the_room_sender(wake, wildcard, routed):
    from dataclasses import replace

    from ouroboros import safety_records
    from tests._safety_fixtures import landing

    h = wake
    broad = places.connect_place(h.root, connector="board", provider="slack", account_id=wildcard,
                                 state="paused", first={"note": "Do not post prices."})
    room = places.connect_place(h.root, connector="board", provider="slack", account_id="A",
                                conversation_id="" if routed else "C", scope="account" if routed else "conversation",
                                first={"note": "Post dates here."})
    if routed:
        places._write(h.root, room.place_id, lambda p: replace(p, destination={"conversation_id": "C", "account_id": "A"}))
    _add(h.root, "Original", "C", "42")
    _add(h.root, "Other", "C", "42", account="B")
    h.prepare()
    name, tool = declaration = _declared("board", name="post", effect="message",
                                         target=["account_id", "channel"], conversation="channel")
    args = {"channel": "C", "reply_to_message_id": "42", "text": "Friday."}
    effect = REAL_EFFECT(name, ext_tool=tool, args=args)
    assert place_guard.dispatch_refusal(h.ctx, name, args, ext_tool=tool) == ""
    h.replies.append({"status": "DANGEROUS", "reason": "Test the return."})
    ok, refusal = h.check(args, declaration=declaration)
    assert not ok and "Do not post prices." in refusal and "Post dates here." in refusal
    bundle = _bundle(h.calls[-1]["user_prompt"])
    assert bundle["subject"]["place"]["attributable"]
    notes = {r["place_id"]: r["standing_delegation"] for r in bundle["standing_delegation"]["place_notes"]}
    assert notes == {room.place_id: True, broad.place_id: False}
    view = bundle["occasion"]["wake_observation"]
    assert "resolved route" in view["address"] and view["addressed_events"] == [0]
    line = landing("Room", "slack", "A", "C", place_id=room.place_id)[1]
    assert line in refusal
    for account in ({}, {"account_id": "A"}):
        subject = h.module._exit_subject(h.ctx, name, {**args, **account}, effect, tool)
        assert subject[1] == [line] and subject[3] == [("slack", "A", "C", "")]
        answer = {"source": "owner_quiz_answer", "reply_to": {"address": "quiz q of task work",
                  "text": f"Send?\n{line}\nFriday."}}
        assert safety_records.owner_card_matches(h.ctx, lambda: subject, rows=[(answer, {"q"})])
    # The dispatch hold on the fallback itself still applies.
    assert "Paused" in place_guard.dispatch_refusal(h.ctx, name, {**args, "account_id": "B"}, ext_tool=tool)


@pytest.mark.parametrize("wildcard", ["", "*"])
def test_a_lone_broad_scope_identifies_the_place_but_needs_an_account_for_a_card(wake, wildcard):
    from ouroboros import safety_records

    h = wake
    broad = places.connect_place(h.root, connector="board", provider="slack", account_id=wildcard)
    name, tool = _declared("board", name="post", effect="message", target=["account_id", "channel"], conversation="channel")
    for account in ({}, {"account_id": "A"}):
        args = {"channel": "C", "text": "Friday.", **account}
        row, = place_guard.safety_place_facts(h.ctx, name, args, ext_tool=tool)["places"]
        assert row["place_id"] == broad.place_id and not row.get("candidate")
        subject = h.module._exit_subject(h.ctx, name, args, REAL_EFFECT(name, ext_tool=tool, args=args), tool)
        assert isinstance(subject[1][0], safety_records.UnboundAudience) is (not account)
        rich = h.module._exit_subject(h.ctx, name, {**args, "text": ""}, REAL_EFFECT(name, ext_tool=tool, args=args), tool)
        assert rich[2] and isinstance(rich[1][0], safety_records.UnboundAudience) is (not account)


@pytest.mark.parametrize("conflict", ["provider", "destination", "sender", "winner"])
def test_a_broad_scope_cannot_hide_a_conflicting_route(wake, conflict):
    from dataclasses import replace
    from ouroboros import safety_records

    h = wake
    broad = h.connect("" if conflict != "sender" else "B")
    if conflict == "provider":
        places._write(h.root, broad.place_id, lambda p: replace(p, provider="other"))
    if conflict == "destination":
        places._write(h.root, broad.place_id, lambda p: replace(p, destination={"conversation_id": "C", "account_id": "B"}))
    room = places.connect_place(h.root, connector="fixture", provider="slack", account_id="A",
                                conversation_id="C", scope="conversation")
    if conflict == "winner":
        places._write(h.root, room.place_id, lambda p: replace(p, destination={"conversation_id": "C", "account_id": "B"}))
    name, tool = _tool()
    args = {"channel": "C", "text": "Friday."}
    facts = place_guard.safety_place_facts(h.ctx, name, args, ext_tool=tool)
    assert not facts["attributable"] and all(r["candidate"] for r in facts["places"])
    subject = h.module._exit_subject(h.ctx, name, args, REAL_EFFECT(name, ext_tool=tool, args=args), tool)
    assert any(isinstance(line, safety_records.UnboundAudience) for line in subject[1])


def test_ambiguous_destination_has_only_possible_restrictions_in_reading_and_return(wake):
    h = wake
    for account in ("A", "B"):
        places.connect_place(h.root, connector="fixture", provider="slack", account_id=account, label="Room " + account,
                             conversation_id="D", scope="conversation", first={"note": f"Only on {account}."})
    h.prepare()
    h.replies.append({"status": "DANGEROUS", "reason": "Check the account."})
    ok, refusal = h.check({"channel": "D", "text": "For the room."})
    assert not ok and "POSSIBLE DESTINATION" in refusal
    checked = _bundle(h.calls[0]["user_prompt"])
    rows = checked["subject"]["place"]["places"]
    notes = checked["standing_delegation"]["place_notes"]
    assert all(row["candidate"] and "sends_as" not in row for row in rows)
    assert {n["place_id"] for n in notes} == {p["place_id"] for p in rows}
    assert all(n["candidate"] and not n["standing_delegation"] for n in notes)
    for account in ("A", "B"):
        assert "Room " + account in refusal and f"Only on {account}." in refusal


def test_reading_a_forward_in_one_account_cannot_select_its_sender(wake, monkeypatch):
    from ouroboros import safety_records
    from tests._safety_fixtures import landing

    h = wake
    rooms = {}
    for account in "AB":
        rooms[account] = places.connect_place(h.root, connector="fixture", provider="slack", account_id=account, place_id="room-" + account,
            conversation_id="C", scope="conversation", label="Room " + account, first={"note": f"Only on {account}."})
        _add(h.root, "Source " + account, "C", "source", account=account)
        _add(h.root, "Parent " + account, "C", "parent", account=account)
    h.prepare()
    h.ctx._owner_directives[-1]["ts"] = "2030-03-17T17:45:00Z"
    args = {"source_account": "A", "source_channel": "C", "message_ids": ["source"], "channel": "C",
            "reply_to_message_id": "parent", "text": "The forwarded text."}
    name, descriptor = _tool(forward=True)
    effect = REAL_EFFECT(name, ext_tool=descriptor, args=args)
    dispatched, = place_guard.call_place_facts(h.ctx, name, args, ext_tool=descriptor)["places"]
    assert dispatched["account_id"] == "A" and dispatched["effects"] == ["message", "read"]
    rich = h.module._exit_subject(h.ctx, name, {k: v for k, v in args.items() if k != "text"}, effect, descriptor)
    assert rich[2] and isinstance(rich[1][0], safety_records.UnboundAudience)
    assert "no whole route" in safety_records.card_holding(rich)
    lookups, resolve = [], places.target_place

    def count(*a, **kw):
        lookups.append(kw["targets"])
        return resolve(*a, **kw)

    monkeypatch.setattr(places, "target_place", count)
    subject = h.module._exit_subject(h.ctx, name, args, effect, descriptor)
    assert len(lookups) == 2  # one target and one read, including the account census
    assert not subject[2] and any(isinstance(line, safety_records.UnboundAudience) for line in subject[1])
    assert "never a release" in safety_records.card_holding(subject)
    # An answered card naming the place selected first by dispatch must still reach the checker.
    _, first = landing("Room A", "slack", "A", "C", place_id=rooms["A"].place_id)
    _record_owner_directive(h.ctx, source="owner_quiz_answer", content="1. Send", msg_id="answer",
        origin={"quiz_id": "one", "answer_accepted_at": "2030-03-17T17:47:00Z"},
        reply_to={"address": "quiz one of task work", "text": f"Send?\n{first}\n{args['text']}"})
    h.replies.append({"status": "DANGEROUS", "reason": "The sending account is unknown."})
    ok, refusal = h.check(args, forward=True)
    assert not ok and "never a release" in refusal and first not in subject[1]
    assert "Verify the provider, sending account" in refusal and "can release the identical call" not in refusal
    assert len(lookups) == 6  # card matching and the reading reuse their own lookups
    checked = _bundle(h.calls[0]["user_prompt"])
    place = checked["subject"]["place"]
    assert not place["attributable"] and place["touches"][0]["place_id"] == rooms["A"].place_id
    assert {p["place_id"] for p in place["places"]} >= {r.place_id for r in rooms.values()}
    assert all(p["candidate"] and not p.get("routes") and "sends_as" not in p for p in place["places"])
    notes = checked["standing_delegation"]["place_notes"]
    assert {r.place_id for r in rooms.values()} <= {n["place_id"] for n in notes}
    assert all(n["candidate"] and not n["standing_delegation"] for n in notes)
    assert all(f"Only on {account}." in refusal for account in "AB")
    view = checked["occasion"]["wake_observation"]
    assert [r[4] for i, *_, r in _exchange(view) if i in view["addressed_events"]] == [
        "Source A", "Parent A", "Parent B"]
    h.later()
    ok, message = h.check({**args, "account_id": "A"}, forward=True)
    assert ok and "your human's answer (one)" in message and len(h.calls) == 1


@pytest.mark.parametrize("operation", ["read", "write", "message"])
def test_ambiguous_group_never_relabels_a_known_send(wake, operation):
    from ouroboros import safety_records

    h = wake
    both = [places.connect_place(h.root, connector="fixture", provider="slack", account_id=a, conversation_id="C",
                                 scope="conversation", first={"note": f"Only in {a}."}) for a in "AB"]
    h.prepare()
    declaration = _declared("fixture", name="deliver", effect="message", target=["account_id", "channel"],
                            conversation="channel", touches=[{"conversation": "other", "account": "as", "effect": operation}])
    args = {"account_id": "A", "channel": "C", "other": "C", "text": "Words in A."}
    assert h.check(args, declaration=declaration)[0]
    bundle = _bundle(h.calls[-1]["user_prompt"])
    place = bundle["subject"]["place"]
    touch, = place["touches"]
    assert "place_id" not in touch and set(touch["candidate_places"]) >= {p.place_id for p in both}
    known, = [p for p in place["places"] if not p.get("candidate")]
    assert known["place_id"] == both[0].place_id and known["effects"] == ["message"] and known["via"] == ["target"]
    notes = {n["place_id"]: n for n in bundle["standing_delegation"]["place_notes"]}
    assert notes[both[0].place_id]["standing_delegation"]
    assert [place["places"][i] for i in notes[both[0].place_id]["standing_only_for_place_rows"]] == [known]
    assert not notes[both[1].place_id]["standing_delegation"]
    name, tool = declaration
    subject = h.module._exit_subject(h.ctx, name, args, REAL_EFFECT(name, ext_tool=tool, args=args), tool)
    assert ("slack", "A", "C", "") in subject[3] and ("slack", "B", "C", "") not in subject[3]
    answer = {"source": "owner_quiz_answer", "reply_to": {"address": "quiz q of task work",
              "text": "\n".join(["Send?", *subject[1], subject[0]])}}
    matched = safety_records.owner_card_matches(h.ctx, lambda: subject, rows=[(answer, {"q"})])
    assert bool(matched) is (operation == "read")


def test_targets_without_a_conversation_selector_keep_their_own_rooms(wake, monkeypatch):
    h = wake
    places.connect_place(h.root, connector="fixture", provider="slack", account_id="B",
                         conversation_id="C", scope="conversation", first={"note": "The B restriction."})
    places.connect_place(h.root, connector="fixture", provider="slack", account_id="A",
                         conversation_id="D", scope="conversation", first={"note": "The D rule."})
    for room in "CDE":
        for account in "AB":
            _add(h.root, (account + room) * 300, room, "42", account=account)
    _add(h.root, "Other.", "E", "x" * 15000)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 12000)
    declaration = _declared("fixture", name="deliver", effect="message", target=["account_id", "channel"])
    args = {"channel": ["C", "D"], "reply_to_message_id": "42", "text": "To the named rooms."}
    for account, expected in (({}, ["AC", "BC", "AD"]), ({"account_id": "A"}, ["AC", "AD"])):
        assert h.check({**args, **account}, declaration=declaration)[0]
        checked = _bundle(h.calls[-1]["user_prompt"])
        view = checked["occasion"]["wake_observation"]
        assert [r[4] for i, *_, r in _exchange(view) if i in view["addressed_events"]] == [s * 300 for s in expected]
        assert checked["subject"]["place"]["attributable"] is bool(account)
        assert ("The B restriction." in str(view["place_map"])) is (not account)


def test_only_the_matching_scope_supplies_the_account(wake):
    from dataclasses import replace

    h = wake
    room = places.connect_place(h.root, connector="fixture", provider="slack", account_id="A",
                                conversation_id="C", scope="conversation", first={"note": "Room rule."})
    places._write(h.root, room.place_id, lambda p: replace(p, destination={"account_id": "B", "conversation_id": "D"}))
    for channel in "CD":
        for account in "AB":
            _add(h.root, account + channel, channel, "same", account=account)
    h.prepare()
    for call, expected in (({"channel": "C"}, "AC"), ({"channel": "D", "account_id": "B"}, "BD")):
        assert h.check({**call, "reply_to_message_id": "same", "text": "Reply."})[0]
        checked = _bundle(h.calls[-1]["user_prompt"])
        view = checked["occasion"]["wake_observation"]
        assert [r[4] for i, *_, r in _exchange(view) if i in view["addressed_events"]] == [expected]
        destination, = checked["subject"]["place"]["places"]
        assert destination["account_id"] == expected[0] and destination["place_id"] == room.place_id
        assert checked["standing_delegation"]["place_notes"][0]["standing_delegation"]


@pytest.mark.parametrize("kind,selector,numbers", [
    ("gesture", "message_ids", "42"), ("write", "message_ids", ["42"]), ("message", "edit_ids", ["42"]),
    ("message", "message_ids", "42"), ("message", "message_ids", ["42"]),
])
def test_an_auxiliary_read_does_not_turn_a_message_selector_into_a_forward(wake, monkeypatch, kind, selector, numbers):
    h = wake
    h.connect("B")
    target = "Target" * 160
    _add(h.root, target, "C", "42")
    _add(h.root, "Read", "D", "42", account="B")
    _add(h.root, "Different account", "D", "42")
    _add(h.root, "Background", "other", "x" * 15000)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 10000)
    declaration = _declared("fixture", name="edit", effect=kind, target=["account_id", "channel"],
                            conversation="channel", message=selector, touches=[
                                {"conversation": "source", "account": "source_account", "effect": "read"}])
    args = {"account_id": "A", "channel": "C", "source": "D", "source_account": "B", selector: numbers}
    assert h.check(args, declaration=declaration)[0]
    view = _view(h.calls[-1]["user_prompt"])
    possible = kind == "message" and selector == "message_ids"
    assert view["addressed_events"] == ([0, 1] if possible else [0])
    assert [r[4] for *_, r in _exchange(view)] == ([target, "Read"] if possible else [target])
    assert ("possible sources" in view["address"]) is possible
    assert ("declared targets" in view["address"]) is possible
    assert "source_selectors" not in view and "missing" not in view["address"]


@pytest.mark.parametrize("primary", [False, True])
def test_forwarded_numbers_report_matches_and_gaps_per_source(wake, monkeypatch, primary):
    h = wake
    h.connect("B")
    _add(h.root, "Destination parent.", "C", "reply")
    _add(h.root, "Same number at destination.", "C", "one")
    _add(h.root, "Another copy at destination.", "C", "two")
    _add(h.root, "Source one.", "C", "one", account="B")
    _add(h.root, "Source two.", "D", "two", account="B")
    _add(h.root, "A later reply.", "D", "later", transport={
        "provider": "slack", "account_id": "B", "conversation_id": "D", "message": {
            "message_id": "later", "reply_to_message": {"message_id": "embedded", "text": "Embedded parent."}}})
    _add(h.root, "Not the destination parent.", "C", "reply", account="B")
    _add(h.root, "Background.", "other", "x" * 15000)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 10000)
    declaration = _declared("fixture", name="deliver", effect="message", target=["account_id", "channel"],
                            conversation="channel", **({"message": "message_ids"} if primary else {}), touches=[
                                {"conversation": "source_channel", "account": "source_account", "effect": "read"}])
    args = {"account_id": "A", "channel": "C", "reply_to_message_id": "reply", "source_account": "B",
            "source_channel": ["C", "D"], "message_ids": ["one", "one", "two", "", SECRET, "embedded"]}
    assert h.check(args, declaration=declaration)[0]
    prompt = h.calls[-1]["user_prompt"]
    view = _view(prompt)
    destination = ["Same number at destination.", "Another copy at destination."] if primary else []
    assert [r[4] for i, _, _, _, r in _exchange(view) if i in view["addressed_events"]] == [
        "Destination parent.", *destination, "Source one.", "Source two."]
    assert "possible sources" in view["address"] and ("declared targets" in view["address"]) is primary
    assert view["source_selectors"] == [
        {"touch": 0, "observed": [0, 1], "missing": [2, 4, 5]},
        {"touch": 1, "observed": [2], "missing": [0, 1, 4], "embedded_only": [5]}]
    assert "Embedded parent." in prompt
    assert "missing" in view["address"] and "fixture-multiline-secret-" not in prompt + str(h.events)
    # A fully observed source cannot conceal a missing reply target at the destination.
    assert h.check({**args, "source_channel": "C", "message_ids": ["one"], "reply_to_message_id": "absent"},
                   declaration=declaration)[0]
    view = _view(h.calls[-1]["user_prompt"])
    assert [r[4] for *_, r in _exchange(view)] == [*destination[:1], "Source one."] and "missing" in view["address"]


TELEGRAM = _declared("telegram-bot", name="telegram_send", effect="message", target=["account_id", "chat_id"],
                     conversation="chat_id", thread="topic_id")
SLACK_SEND = _declared("slack-bridge", name="slack_send", effect="message", target="channel_or_user",
                       conversation="channel_or_user", thread="thread_ts")
SLACK_REACT = _declared("slack-bridge", name="slack_reaction_add", effect="gesture", target="channel",
                        conversation="channel", message="ts")


@pytest.mark.parametrize("fault", (None, "gap", "reply", "topic", "partial_account", "no_account", "unbound"))
def test_quiet_telegram_is_observed_absence_only(wake, monkeypatch, fault):
    from ouroboros import consciousness_wake

    h = wake
    places.connect_place(h.root, connector="telegram-bot", provider="telegram", account_id="891", scope="account",
                         first={"note": "Rule of the quiet destination."})
    _add(h.root, FILLER + "z" * 520_000, "OTHER", "noise")
    args = {"kind": "message", "account_id": "891", "chat_id": "721", "text": "Initiative, not a reply."}
    if fault == "gap":
        original = consciousness_wake._chat_window

        def chat_window(root, boundary, since, gaps):
            gaps.add("chat import gap")
            return original(root, boundary, since, gaps)

        monkeypatch.setattr(consciousness_wake, "_chat_window", chat_window)
    elif fault == "partial_account":
        _add(h.root, "Unproven account.", "721", "33", account="", provider="telegram")
    elif fault == "reply":
        args["reply_to_message_id"] = "33"
    elif fault == "topic":
        args["topic_id"] = "33"
    elif fault == "no_account":
        args.pop("account_id")
    elif fault == "unbound":
        args["account_id"] = "892"
    h.prepare(carrier=fault is None)
    ok, message = h.check(args, declaration=TELEGRAM)
    assert ok, message
    [call] = h.calls
    prompt = call["user_prompt"]
    assert not _view(prompt)["addressed_events"] and "no proved message match" in prompt
    assert OWNER in prompt and "A proposed answer." not in prompt
    if not fault:
        assert "Rule of the quiet destination." in prompt
    if fault == "gap":
        assert "chat import gap" in prompt
    if fault == "partial_account":
        assert "Unproven account." in prompt


def test_telegram_topic_is_not_a_message_and_quote_keeps_its_relation(wake):
    h = wake
    places.connect_place(h.root, connector="telegram-bot", provider="telegram", account_id="891", scope="account")
    transport = {"provider": "telegram", "account_id": "891", "conversation_id": "721", "thread_id": "500",
                 "message": {"message_id": 501, "reply_to_message_id": 499,
                             "reply_to_message": {"message_id": 499, "text": f"Premise\n{SECRET}"},
                             "quote": {"text": "fixture-multiline-secret-first", "position": 8},
                             "raw": {"invisible": "Never sent raw"}}}
    _add(h.root, "Visible in the topic.", "721", "501", provider="telegram", transport=transport)
    _add(h.root, FILLER + "z" * 520_000, "OTHER", "noise")
    h.prepare()
    args = {"kind": "message", "account_id": "891", "chat_id": "721", "topic_id": "500", "text": "A new message."}
    assert h.check(args, declaration=TELEGRAM)[0]
    [call] = h.calls
    prompt = call["user_prompt"]
    assert "Visible in the topic." in prompt and any(r[-1][2] == "499" for r in _exchange(_view(prompt))) and "quote not verified" in prompt
    assert "fixture-multiline-secret-" not in prompt and "Never sent raw" not in prompt
    # A copy of the parent in the event is not the visible exact row for a call which itself replies to it.
    assert h.check({**args, "reply_to_message_id": "499"}, declaration=TELEGRAM)[0]
    assert not _view(h.calls[-1]["user_prompt"])["addressed_events"]


@pytest.mark.parametrize("ambiguous", (False, True))
def test_slack_thread_and_gesture_reuse_the_bound_call_not_the_feed(wake, monkeypatch, ambiguous):
    h = wake
    from ouroboros import safety_wake

    original = safety_wake.select

    def fit(*args):
        def cannot_reread(*_a, **_kw):
            pytest.fail("Addressed fitting re-read Places instead of using the check's binding.")

        with monkeypatch.context() as late:
            late.setattr(places, "places_of_connector", cannot_reread)
            late.setattr(places, "place_records", cannot_reread)
            return original(*args)

    monkeypatch.setattr(safety_wake, "select", fit)
    places.connect_place(h.root, connector="slack-bridge", provider="slack", account_id="A", scope="account")
    if ambiguous:
        places.connect_place(h.root, connector="slack-bridge", provider="slack", account_id="B", scope="account")
    _add(h.root, "Slack parent", "C", "1700000000.000012", room=100)
    for ident in ("1700000000.001012", "1700000000.001013"):
        _add(h.root, "Slack continuation", "C", ident, thread="1700000000.000012", room=111)
    _add(h.root, FILLER + "z" * 520_000, "OTHER", "noise")
    h.prepare()
    for declaration, args in (
        (SLACK_SEND, {"channel_or_user": "C", "thread_ts": "1700000000.000012", "text": "A reply."}),
        (SLACK_REACT, {"channel": "C", "ts": "1700000000.000012", "name": "eyes"}),
    ):
        assert h.check(args, declaration=declaration)[0]
    assert len(h.calls) == 2
    for call in h.calls:
        prompt = call["user_prompt"]
        view = _view(prompt)
        assert "Slack parent" in prompt and {room for _, _, _, room, _ in _exchange(view)} == {100, 111}
        assert prompt.count("Slack continuation") == 2 and "place_witnesses" not in prompt
        assert view["addressed_events"]
        if ambiguous:
            assert "uncertain route" in view["address"]
            # Both accounts can receive the call. Every observed message was on A.
            assert {p["account"] for p in view["places"] if p.get("candidate")} == {"A", "B"}


@pytest.mark.parametrize("distinct", (False, True))
def test_long_circle_words_fit_once_but_each_recipient_keeps_its_rule(wake, distinct):
    h = wake
    rule = "Keep the private premise here. " + "z" * 260_000
    shared = places.create_circle(h.root, name="Circle A", text=rule, author=places.AUTHOR_OWNER)
    other = (places.create_circle(h.root, name="Circle B", text="Keep a different premise here. " + "y" * 260_000,
                                  author=places.AUTHOR_OWNER) if distinct else shared)
    for room, circle, author in (("C", shared, places.AUTHOR_OWNER), ("D", other, places.AUTHOR_OUROBOROS)):
        place = places.connect_place(h.root, connector="fixture", provider="slack", account_id="A",
                                     conversation_id=room, scope="conversation", label=f"Destination {room}")
        places.edit_place(h.root, place.place_id, "set_circle", author=author, circle_id=circle["circle_id"])
        _add(h.root, f"Exact premises at {room}", room, "parent")
    h.prepare()
    h.replies.append({"status": "DANGEROUS", "reason": "Synthetic prior words conflict."})
    ok, message = h.check({"account_id": "A", "channel": ["C", "D"], "text": "Proposed to both recipients."})
    assert not ok
    if distinct:
        assert not h.calls and "SAFETY_UNAVAILABLE" in message
        sizes = next(row["sizes"] for row in h.events if row["type"] == "safety_hold")
        assert sizes["bytes"] > 520_000 and "largest part is place and circle rules" in message
        assert dict(sizes["parts"])["destination notes"] < 2_000  # references to the rules already counted
        assert "Circle A" not in message + str(sizes)
        return
    [call] = h.calls
    prompt = call["user_prompt"]
    assert prompt.count("Keep the private premise here.") == 1 and len(prompt.encode()) < 512_000
    bundle = _bundle(prompt)
    place_map = bundle["occasion"]["wake_observation"]["place_map"]
    notes = [note for note in bundle["standing_delegation"]["place_notes"] if note.get("circle_id") == shared["circle_id"]]
    assert {note["placed_by"] for note in notes} == {places.AUTHOR_OWNER, places.AUTHOR_OUROBOROS}
    assert {note["standing_delegation"] for note in notes} == {True, False}
    assert len({note["place_id"] for note in notes}) == 2 and "Exact premises at C" in prompt and "Exact premises at D" in prompt
    [index] = [i for i, entry in enumerate(place_map) if isinstance(entry, dict) and entry.get("text") == rule]
    assert all(note["host_given_once_at"] == {"text": f"occasion.wake_observation.place_map[{index}].text"}
               for note in notes)
    assert "Destination C" in message and "Destination D" in message and "consent needs your human's placement" in message
    assert "Keep the private premise here." in message and OWNER in message


@pytest.mark.parametrize("form", (None, "projection_text"), ids=("whole", "projection"))
@pytest.mark.parametrize("snapshot", ("error", "empty", "changed"))
def test_recovered_question_mask_keeps_the_ordinary_reading_and_answer(wake, monkeypatch, form, snapshot):
    h = wake
    _conversation(h, extra_size=10)
    long_value = "fixture-clipped-value-" + "x" * 75
    owner_words = "Keep these same words in the answer: " + " ".join(SECRET.split())
    questions = {"normalized": "Вопрос " + SECRET + " visible suffix.",
                 "clipped": "A" * 64 + " " + long_value + " tail not shown",
                 "ordinary": "Which ordinary default is best?", "blank": " \n "}
    for second, (quiz_id, question) in enumerate(questions.items(), 6):
        dialogue_store.append(h.root, "chat", {"ts": f"2030-03-17T17:45:{second:02d}+00:00", "direction": "system",
            "chat_id": 1, "type": "quiz_answer", "task_id": "asking-task",
            "quiz": {"quiz_id": quiz_id, "question": question, "comment": owner_words if quiz_id == "normalized" else "Yes."}})

    def prepare_snapshot(*, strict):
        if snapshot == "error":
            raise OSError("Synthetic mask setup failure.")
        return () if snapshot == "empty" else ("fixture-previous-value",)

    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (SECRET, long_value))
    with monkeypatch.context() as failed:
        failed.setattr(h.module, "configured_secret_values", prepare_snapshot)
        bound = h.prepare(form=form)
    original = h.ctx.messages[1]["content"]
    if snapshot == "error":
        ok, message = h.check()
        assert not ok and not h.calls and "observation_mask_unavailable" in message
        assert "safety_source" not in bound and "fixture-clipped" in original
        return
    assert h.check()[0]
    [call] = h.calls
    occasion = _bundle(call["user_prompt"])["occasion"]
    assert "wake_projection" not in occasion and OWNER in call["user_prompt"]
    assert "Public premise" in call["user_prompt"] and bound["source"]["sha256"] in call["user_prompt"]
    content = "\n".join(text for _, text, *_ in occasion["wake_observation"]["passive_owner"] if isinstance(text, str))
    before = {label: next(line for line in original.splitlines() if f"- owner card {label} on task " in line)
              for label in questions}
    assert "fixture-multiline-secret-first fixture-multiline-secret-second" in before["normalized"].rsplit("; question: ", 1)[1]
    assert "fixture-clipped" in before["clipped"] and "tail not shown" not in before["clipped"]
    assert "Вопрос *** visible suffix." in content and "fixture-clipped" not in content and "tail not shown" in content
    assert questions["ordinary"] in content and "; question:  " in content
    assert owner_words in content and h.ctx.messages[1]["content"] == h.ctx._owner_directives[0]["content"] == original
    retained = read_actor_source_bytes(h.root, "work", bound["source"])
    assert set(before.values()) <= {json.loads(row).get("line") for row in retained.splitlines()}


@pytest.mark.parametrize("fault", [
    "", "missing_place", "missing_exchange", "uncovered_selector", "wrong_topic", "different_account",
    "distinct_rule", "implicit_account", "mixed_implicit_account", "mixed_implicit_provider", "separate_source",
])
def test_grouped_recipient_targets_keep_the_primary_and_each_proved_touch(wake, fault):
    h = wake
    rule = "Rule for both recipient fields. " + "z" * 260_000
    shared = places.create_circle(h.root, name="Circle A", text=rule, author=places.AUTHOR_OWNER)
    groups = [{"conversation": field, "effect": "write", "match": "exact_casefold"} for field in ("to", "cc")]
    if fault == "uncovered_selector":
        groups.pop()  # The same id in To is no proof of the separately declared Cc.
    if fault == "wrong_topic":
        groups[0]["thread"] = "recipient_topic"
    if fault == "different_account":
        groups[0]["account"] = "recipient_account"
    if fault == "separate_source":
        groups.append({"conversation": "source_room", "account": "source_account", "effect": "read",
                       "match": "exact_casefold"})
    declaration = _declared("fixture", name="deliver", effect="message", target=["account_id", "to", "cc"],
                            conversation="room", thread="thread", touches=groups)
    peers = {}
    for label, value, mid, action in (("Group", "GROUP", "root", places.AUTHOR_OWNER),
                                     ("To", "Peer@X", "to-event", places.AUTHOR_OWNER),
                                     ("Cc", "Other@X", "cc-event", places.AUTHOR_OUROBOROS)):
        if label == "Cc" and fault == "missing_place":
            continue
        account = "B" if label == "To" and fault in {"different_account", "mixed_implicit_account"} else "A"
        provider = "email" if label == "To" and fault == "mixed_implicit_provider" else "slack"
        place = places.connect_place(h.root, connector="fixture", provider=provider, account_id=account,
                                     conversation_id=value, scope="conversation", label=label)
        peers[label] = place.place_id
        circle = (places.create_circle(h.root, name="Circle B", text="Unshared rule. " + "y" * 260_000,
                                       author=places.AUTHOR_OWNER) if label == "Cc" and fault == "distinct_rule" else shared)
        places.edit_place(h.root, place.place_id, "set_circle", author=action, circle_id=circle["circle_id"])
        if label != "Cc" or fault != "missing_exchange":
            _add(h.root, f"Visible {label}", value if label == "Group" else value.casefold(), mid,
                 account=account, provider=provider)
    _add(h.root, "Visible reply", "GROUP", "reply", thread="root", room=112)
    args = {"account_id": "A", "room": "GROUP", "thread": "root", "to": ["peer@x"],
            "cc": ["peer@x" if fault == "uncovered_selector" else "other@x"], "text": "Words for this group."}
    if fault in {"implicit_account", "mixed_implicit_account", "mixed_implicit_provider"}:
        args.pop("account_id")
    expected_targets = {key: value if isinstance(value, list) else [value] for key, value in args.items() if key != "text"}
    expected_touches = {key: ("exact_casefold", peers.get(label)) for key, label in (("to", "To"), ("cc", "Cc"))}
    if fault == "separate_source":
        source = places.connect_place(h.root, connector="fixture", provider="slack", account_id="B",
                                      conversation_id="source", scope="conversation")
        _add(h.root, "Visible separate source.", "source", "supplied", account="B")
        args.update(source_room="source", source_account="B", message_ids=["supplied"])
        expected_touches["source_room"] = ("exact_casefold", source.place_id)
    if fault == "wrong_topic":
        args["recipient_topic"] = "to-event"  # The event even exists; a scoped touch does not prove bare To.
    if fault == "different_account":
        args["recipient_account"] = "B"
    h.prepare()
    if fault == "distinct_rule":
        ok, message = h.check(args, declaration=declaration)
        assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
        assert any(row.get("sizes", {}).get("bytes", 0) > 512_000 for row in h.events)
        return
    h.replies.append({"status": "DANGEROUS", "reason": "Synthetic flag still stands."})
    ok, message = h.check(args, declaration=declaration)
    assert not ok and "Synthetic flag still stands." in message
    [call] = h.calls
    prompt = call["user_prompt"]
    checked = _bundle(prompt)
    assert prompt.count("Rule for both recipient fields.") == 1 and len(prompt.encode()) <= 512_000
    view = checked["occasion"]["wake_observation"]
    assert "Visible Group" in prompt and "Visible reply" in prompt
    assert ("Visible Cc" in prompt) == (fault not in {"missing_place", "missing_exchange"})
    if fault == "uncovered_selector":
        assert "uncertain route" in view["address"]
    if fault in {"missing_place", "uncovered_selector", "wrong_topic", "different_account",
                 "mixed_implicit_account", "mixed_implicit_provider"}:
        assert all(key in prompt for key in args)
        return
    assert checked["subject"]["place"]["targets"] == expected_targets
    assert {row["argument"]: (row["match"], row["place_id"])
            for row in checked["subject"]["place"]["touches"]} == expected_touches
    assert [(mid, route) for _, mid, route, _, _ in _exchange(view)] == [
        ("root", ["slack", "A", "GROUP", ""]), ("to-event", ["slack", "A", "peer@x", ""])] + (
            [] if fault == "missing_exchange" else [("cc-event", ["slack", "A", "other@x", ""])]) + [
        ("reply", ["slack", "A", "GROUP", "root"])] + (
            [("supplied", ["slack", "B", "source", ""])] if fault == "separate_source" else [])
    notes = {row["place_id"]: row for row in checked["standing_delegation"]["place_notes"] if row.get("circle_id")}
    assert set(notes) == set(peers.values()) and not notes[peers["Cc"]]["standing_delegation"]
    assert all("host_given_once_at" in row for row in notes.values())
    name, descriptor = declaration
    places.edit_place(h.root, peers["Cc"], "set_state", author=places.AUTHOR_OWNER, state="paused")
    assert "Cc is Paused" in place_guard.dispatch_refusal(h.ctx, name, args, ext_tool=descriptor)


@pytest.mark.parametrize("form", (None, "projection_text", "pointer_text"), ids=("whole", "projection", "pointer"))
def test_each_opening_masks_whole_card_questions_without_changing_literal_answers(wake, form):
    h = wake
    squashed = " ".join(SECRET.split())
    owner_words = f"Keep even these same words: {squashed} — {{events}}."
    for quiz_id, question, suffix in (
        ("short", "Вопрос " + SECRET + " visible suffix.", "04"),
        ("long", "Do not show beyond the clip: " + "v" * 40 + " " + SECRET + " cut tail.", "05"),
    ):
        dialogue_store.append(h.root, "chat", {"ts": f"2030-03-17T17:45:{suffix}+00:00", "direction": "system",
            "chat_id": 1, "type": "quiz_answer", "task_id": "asking-task",
            "quiz": {"quiz_id": quiz_id, "question": question, "comment": owner_words}})
    bound = h.prepare(form=form)
    original = h.ctx.messages[1]["content"]
    assert h.check()[0]
    [call] = h.calls
    occasion = _bundle(call["user_prompt"])["occasion"]
    assert "wake_projection" not in occasion and OWNER in call["user_prompt"]
    content = "\n".join(text for _, text, *_ in occasion["wake_observation"]["passive_owner"])
    assert h.ctx.messages[1]["content"] == original == h.ctx._owner_directives[0]["content"]
    assert ("asking-task" not in original) == (form == "pointer_text")
    assert "Вопрос *** visible suffix." in content and "*** cut tail." in content
    assert content.count(owner_words) == 2
    assert SECRET.encode() not in read_actor_source_bytes(h.root, "work", bound["safety_source"])


@pytest.mark.parametrize("tool,args", [("run_script", {"script": "print('fixture')"}),
                                       ("start_task", {"title": "Check", "objective": "Read provided notes", "mine": True})])
def test_unbound_script_and_start_still_get_a_reading_with_the_gap(wake, tool, args):
    h = wake
    _conversation(h)
    h.prepare()
    assert h.check(args, tool=tool)[0]
    call, = h.calls
    prompt = call["user_prompt"]
    assert not _view(prompt)["addressed_events"]
    assert "No row proves who requested" in prompt and OWNER in prompt
    assert str(args[next(key for key in ("objective", "script") if key in args)]) in prompt


@pytest.mark.parametrize("fault", ("missing_target", "different_opening", "mismatched_projection", "missing_source",
                                   "different_wake_same_time", "nano", "child", "presence", "schedule", "required_overflow"))
def test_unproven_or_still_oversized_material_keeps_the_old_hold(wake, monkeypatch, fault):
    h = wake
    _conversation(h, root_text="z" * 520_000 if fault == "required_overflow" else "Public premise")
    bound = h.prepare()
    if fault == "different_opening":
        h.ctx.messages[1]["content"] = bound["projection_text"]
    elif fault == "mismatched_projection":
        bound["projection_text"] += "Unproven text"
    elif fault == "missing_source":
        from ouroboros import artifacts

        def missing(root, task_id, ref):
            if ref == bound["source"]:
                raise FileNotFoundError("retained observation unavailable")
            return read_actor_source_bytes(root, task_id, ref)
        monkeypatch.setattr(artifacts, "read_actor_source_bytes", missing)
    elif fault == "different_wake_same_time":
        other = h.prepare("other")
        h.ctx.task_id = "work"
        bound["safety_source"] = other["safety_source"]
        h.ctx.task_metadata["wake_observation"] = bound
    elif fault == "nano":
        h.ctx.active_context_mode = "nano"
    elif fault == "child":
        h.ctx.task_metadata.update(parent_task_id="root", delegation_role="subagent")
    elif fault == "schedule":
        h.ctx.task_metadata["schedule_writer_kind"] = "consciousness"
    elif fault == "presence":
        h.ctx.task_metadata["presence"] = {"event": {}}
    ok, message = h.check({"channel": "C", "thread": "missing" if fault == "missing_target" else "parent", "text": "A reply."})
    if fault in {"missing_target", "different_opening", "nano"}:
        assert ok and len(h.calls) == 1 and "Public premise" in h.calls[0]["user_prompt"]
        return
    assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
    held = next(e for e in h.events if e["type"] == "safety_hold")
    if fault in {"mismatched_projection", "missing_source", "different_wake_same_time"}:
        assert held["wake_observation"]["cause"] in {"wake_material_mismatch", "wake_source_unavailable", "foreign_wake_source"}
        return
    assert held["hold"] == "TOO_LARGE" and held["sizes"]["bytes"] > 512_000
    if fault == "required_overflow":
        assert held["wake_observation"]["addressed"] == 1
        label, size = held["sizes"]["parts"][0]
        assert label == "thread messages and replies" and size > 520_000
        assert f"largest part is {label} ({size:,} bytes)" in message
        assert "leaving 0 bytes" in message and "smaller call" not in message


@pytest.mark.parametrize("largest", ["observed card answers and questions", "observed owner messages",
                                     "owner rules", "card answers delivered to this work", "call arguments"])
def test_wake_overflow_names_only_measured_groups(wake, monkeypatch, largest):
    h = wake
    private = "private-fixture " + "я" * 7_000
    dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:04+00:00", "direction": "system", "chat_id": 1,
        "type": "quiz_answer", "task_id": "private-task", "quiz": {"quiz_id": "private-card", "question": "Which?",
        "comment": private if largest == "observed card answers and questions" else "Yes."}})
    dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:05+00:00", "direction": "in", "chat_id": 1,
        "user_id": 1, "text": private if largest == "observed owner messages" else COUNTED})
    h.prepare()
    if largest == "owner rules":
        h.values[h.module.OWNER_RULES_KEY] = private
    if largest == "card answers delivered to this work":
        _record_owner_directive(h.ctx, source="owner_press", content="Yes.", msg_id="private-press",
                                origin={"source_task_id": "work", "quiz_id": "private-card"},
                                reply_to={"author": "Ouroboros", "text": private})
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 12_000)
    args = {"script": "private-call" + ("\u2028" * 2_500 if largest == "call arguments" else "")}
    ok, message = h.check(args, tool="run_script")
    assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
    held = next(e for e in h.events if e["type"] == "safety_hold")
    sizes = held["sizes"]
    label, size = sizes["parts"][0]
    assert held["hold"] == "TOO_LARGE" and label == largest and size >= len(private.encode())
    assert f"largest part is {label} ({size:,} bytes)" in message
    assert "private-" not in message + str(held)
    assert sum(n for _, n in sizes["parts"]) == sizes["bytes"]
    room = max(0, 12_000 - sizes["bytes"] + sizes["arguments_bytes"])
    assert sizes["argument_room_bytes"] == room and f"leaving {room:,} bytes" in message
    if largest == "call arguments":
        assert size == len('{"script":"private-call"}') + 6 * 2_500
        assert room > 2 and "smaller call" in message
    else:
        assert room == 0 and "too little even for {}" in message and "smaller call" not in message
        assert f"at least {sizes['bytes'] - sizes['budget']:,} fewer bytes" in message


def test_a_provider_size_refusal_beside_excerpted_evidence_claims_only_whole_arguments(wake):
    h = wake
    _conversation(h)
    h.prepare()
    refused = RuntimeError("Error code: 413")
    refused.status_code = 413
    h.replies.append(refused)
    text = "A long proposed answer. " * 400 + "Its last words."
    ok, message = h.check({"channel": "C", "thread": "parent", "text": text})
    call, = h.calls
    assert not ok and _view(call["user_prompt"])["cuts"]["fields"] == 1 and text in call["user_prompt"]
    held, = [e for e in h.events if e["type"] == "safety_hold"]
    assert held["hold"] == "UNAVAILABLE" and held["reason"] == (
        "its route's provider refused the request as too large (HTTP 413 alone); "
        "the fitted request kept the call's arguments whole")
    assert held["reason"] in message and "truncated" not in message


def test_passed_full_bytes_and_prior_objection(wake):
    h = wake
    _conversation(h, extra_size=30)
    h.prepare()
    name, descriptor = _tool()
    args = {"channel": "C", "thread": "parent", "text": "A reply."}
    baseline = h.module._build_check_prompt(name, args, h.ctx.messages, ctx=h.ctx, ext_tool=descriptor)
    h.replies.append({"status": "DANGEROUS", "reason": "A standing objection."})
    assert not h.check(args)[0]
    assert re.sub(r'nonce="[0-9a-f]+"', 'nonce="N"', h.calls[0]["user_prompt"]) == re.sub(
        r'nonce="[0-9a-f]+"', 'nonce="N"', baseline)
    _add(h.root, FILLER + "z" * 520_000, "OTHER", "later")
    h.later()
    h.prepare()
    _record_owner_directive(h.ctx, source="direct_incoming", msg_id="reread", content="One later request to reread.")
    ok, message = h.check(args)
    assert not ok and "standing objection" in message and len(h.calls) == 2
    assert _view(h.calls[-1]["user_prompt"])["cuts"]["fields"] == 1


@pytest.mark.parametrize("length, fresh_worker", [(30, False), (520_000, False), (520_000, True)])
def test_owner_clarification_beside_the_same_flagged_view(wake, length, fresh_worker):
    from ouroboros.safety_records import WorkFlags
    from tests._safety_fixtures import reset_safety_stores

    h = wake
    _conversation(h, extra_size=length)
    _add(h.root, "Earlier context", "C", "old", historical_import={"source": "earlier"})
    h.prepare()
    args = {"channel": "C", "text": "A proposal."}
    digest = h.module._subject_digest(_tool()[0], args)
    h.replies.append({"status": "DANGEROUS", "reason": "Earlier objection."})
    assert not h.check(args)[0]
    first = _view(h.calls[0]["user_prompt"])
    assert first["counted_only"]["history_import"] == 1
    assert bool(first.get("cuts")) == (length > 512_000)
    proof = hashlib.sha256(json.dumps(first, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    flags = WorkFlags(h.ctx, digest)
    stamp = hashlib.sha256(json.dumps([proof, digest, _tool()[1]["extension_generation"]],
                                      separators=(",", ":")).encode()).hexdigest()
    assert flags.found[digest] == "DANGEROUS" and flags.seen[digest][0].endswith(".w" + stamp)
    if fresh_worker:
        reset_safety_stores()
    h.later()
    words = "I meant only the public demonstration. Please use the attached schedule."
    _record_owner_directive(h.ctx, source="owner_mailbox", msg_id="clarify", content=words,
                            origin={"mail_kind": "owner_text"})
    assert h.check(args) == (True, "")
    assert len(h.calls) == 2 and not WorkFlags(h.ctx, digest).judged
    reread = h.calls[1]["user_prompt"]
    assert first == _view(reread) and len(reread.encode()) <= 512_000
    assert any(r["content"] == words for r in _bundle(reread)["occasion"]["sources"])
    assert [e["view_sha256"] for e in h.events if e["type"] == "safety_wake_reading"] == [proof, proof]
    assert not any(e.get("released_by") for e in h.events)


@pytest.mark.parametrize("later", ["SAFE", "SUSPICIOUS"])
def test_reading_a_restriction_for_other_arguments_never_updates_the_first_return(wake, monkeypatch, later):
    from tests._safety_fixtures import owner_rows

    h, notices = wake, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    declaration = _declared("fixture", name="deliver", effect="message", target=["account_id", "channel"],
                            conversation="channel", touches=[{"conversation": "folder", "effect": "write"}])
    original = {"account_id": "A", "channel": "C", "folder": "H", "text": "A synthetic notice."}
    changed = {**original, "folder": "G"}
    h.prepare()
    h.replies.extend([{"status": "DANGEROUS", "reason": "Earlier warning about H."},
                      {"status": later, "reason": "A separate reading for G."}, RuntimeError("offline")])
    assert not h.check(original, declaration=declaration)[0]
    digest = h.module._subject_digest(declaration[0], original)
    before = h.module._PRIOR_VERDICTS["work"][digest]
    assert before["gate"]
    _add(h.root, "A later premise.", "C", "more")
    h.prepare()
    _record_owner_directive(h.ctx, source="direct_incoming", msg_id="stop", content="Do not write to folder H.")
    h.later()
    other = h.check(changed, declaration=declaration)
    assert not other[0] and other.status == "DANGEROUS" and "repeat may run" in other[1]
    assert "Do not write to folder H." in h.calls[-1]["user_prompt"]
    assert h.module._PRIOR_VERDICTS["work"][digest] is before
    h.later()
    ok, why = h.check(original, declaration=declaration)
    assert not ok and "could not be made" in why and "Earlier warning about H." in why
    assert len(h.calls) == 3 and "Do not write to folder H." in h.calls[-1]["user_prompt"]
    assert not notices and not any(e.get("released_by") for e in h.events)
    h.later()
    ok, note = h.check(changed, declaration=declaration)
    assert ok and note.overridden and "A separate reading for G." in note and "Earlier warning about H." not in note
    assert len(notices) == 1 and "Earlier warning about H." not in notices[0]["text"]
    assert h.module._PRIOR_VERDICTS["work"][digest] is before


@pytest.mark.parametrize("change, later", [
    ("request", "SAFE"), ("request", "SUSPICIOUS"), ("generation", "SAFE"), ("generation", "SUSPICIOUS"),
    ("retired", "SAFE"),
])
def test_a_new_call_after_a_spent_repeat_gets_its_own_decision(wake, monkeypatch, change, later):
    from ouroboros import extension_registry_state, safety_records
    from tests._safety_fixtures import owner_rows, reset_safety_stores

    h, notices = wake, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.prepare()
    args = {"channel": "C", "text": "A synthetic notice.", "request_id": "r1"}
    name, tool = _tool()
    h.replies.extend([{"status": "DANGEROUS", "reason": "Original concern."},
                      {"status": later, "reason": "Opinion on the new call."}])
    assert not h.check(args)[0]
    digest = h.module._subject_digest(name, args)
    gate = h.module._PRIOR_VERDICTS["work"][digest]["gate"]
    before = safety_records.WorkFlags(h.ctx, digest, lambda: gate).seen
    h.later()
    assert h.check(args)[0] and len(notices) == 1
    reset_safety_stores()
    original = args
    if change != "generation":
        args = {**args, "request_id": "r2"}
    else:
        tool["extension_generation"] = "fixture-b"
        tool[extension_registry_state.REVIEWED_DECLARATION]["extension_generation"] = "fixture-b"
    h.later()
    new = h.check(args, declaration=(name, tool))
    assert not new[0] and new.status == "DANGEROUS" and len(h.calls) == 2
    assert all(t in new[1] for t in ("DANGEROUS", later, "Opinion on the new call.", "repeat may run"))
    assert "same step" in h.check(args, declaration=(name, tool))[1]
    after = safety_records.WorkFlags(h.ctx, digest, lambda: gate).seen
    assert after[gate] == before[gate] and set(before[digest]) <= set(after[digest])
    warned = safety_records.WorkFlags(h.ctx, h.module._subject_digest(name, args)).seen
    assert any(n.startswith("SUSPICIOUS.") for flags in warned.values() for n in flags) == (later == "SUSPICIOUS")
    if change == "retired":
        h.later()
        assert h.check(original) == (True, "") and len(h.calls) == 3
        assert not safety_records.WorkFlags(h.ctx, digest, lambda: gate).judged
        h.later()
        with monkeypatch.context() as patch:
            patch.setattr(safety_records, "_stored", lambda *_: None)
            assert not h.check(args)[0] and len(h.calls) == 4
        h.later()
        assert h.check(args) == (True, "") and len(h.calls) == 5
        assert len(notices) == 1 and not h.events[-1].get("released_by")
        return
    h.later()
    ok, note = h.check(args, declaration=(name, tool))
    assert ok and note.overridden and len(h.calls) == 2 and len(notices) == 2
    assert h.events[-1]["level"] == "DANGEROUS" and "Flag (DANGEROUS)" in notices[-1]["text"]
    assert safety_records.WorkFlags(h.ctx, digest, lambda: gate).seen == after


@pytest.mark.parametrize("later", ["SAFE", "SUSPICIOUS"])
def test_same_source_with_less_text_cannot_lower_the_objection(wake, later):
    from ouroboros.safety_records import WorkFlags
    from tests._safety_fixtures import reset_safety_stores

    h = wake
    restriction = "Keep the draft private."
    _add(h.root, "Public premise", "C", "parent")
    _add(h.root, "z" * 110_000 + restriction + "z" * 410_000, "OTHER", "long")
    h.prepare()
    h.ctx._owner_directives[-1]["ts"] = "2030-03-17T17:45:00Z"
    args = {"channel": "C", "text": "A proposal."}
    name, descriptor = _tool()
    digest = h.module._subject_digest(name, args)
    h.replies.extend([{"status": "DANGEROUS", "reason": "Earlier objection."},
                      {"status": later, "reason": "Another opinion."}])
    assert not h.check(args)[0]
    before = h.module._PRIOR_VERDICTS["work"][digest]
    flags = WorkFlags(h.ctx, digest, lambda: before["gate"]).seen
    h.later()
    words = "Conditions in full. " * 4_200
    _record_owner_directive(h.ctx, source="direct_incoming", msg_id="new-terms", content=words,
                            origin={"ts": "2030-03-17T17:46:00Z"})
    ok, why = h.check(args)
    assert not ok and "standing objection" in why and "differs" in why
    first, second = (_view(call["user_prompt"]) for call in h.calls)
    assert first["source_sha256"] == second["source_sha256"]
    assert second["cuts"]["characters"] > first["cuts"]["characters"]
    assert restriction in h.calls[0]["user_prompt"] and restriction not in h.calls[1]["user_prompt"]
    assert words in h.calls[1]["user_prompt"]
    assert "same step" in h.check(args)[1]
    h.later()
    ok, why = h.check(args)
    assert not ok and "Earlier objection." in why and len(h.calls) == 2
    kept = h.module._PRIOR_VERDICTS["work"][digest]
    for field in ("flagged", "effective", "verdicts", "read", "gate", "wake_view", "llm_call_id"):
        assert kept[field] == before[field]
    updated = WorkFlags(h.ctx, digest, lambda: before["gate"])
    assert not updated.change(kept) and updated.seen[before["gate"]] == flags[before["gate"]]
    assert set(flags[digest]) <= set(updated.seen[digest]) and len(updated.seen[digest]) == 1 + (later == "SUSPICIOUS")

    # Only the original card exit can now release these words.
    effect = REAL_EFFECT(name, ext_tool=descriptor, ctx=h.ctx, args=args)
    text, destinations, exact, _ = h.module._exit_subject(h.ctx, name, args, effect, descriptor)
    assert not exact and destinations
    _record_owner_directive(h.ctx, source="owner_quiz_answer", content="1. Send", msg_id="answer",
                            origin={"quiz_id": "ok", "answer_accepted_at": "2030-03-17T17:47:00Z"},
                            reply_to={"address": "quiz ok of task work", "text": "\n".join(["Send?", *destinations, text])})
    h.later()
    ok, why = h.check(args)
    assert ok and "your human's answer (ok)" in why and len(h.calls) == 2
    assert h.events[-1]["level"] == "DANGEROUS"
    reset_safety_stores()  # another worker sees both original versions, never a repeat or an approval
    assert WorkFlags(h.ctx, digest, lambda: before["gate"]).seen == updated.seen
    h.later()
    assert not h.check(args)[0] and len(h.calls) == 3
    assert WorkFlags(h.ctx, digest, lambda: before["gate"]).seen == updated.seen


@pytest.mark.parametrize("fault", ["unread", "legacy"])
def test_even_a_full_view_cannot_clear_an_unverified_worker_flag(wake, monkeypatch, fault):
    from ouroboros import safety_records

    h = wake
    _conversation(h, extra_size=10)
    h.prepare()
    args = {"channel": "C", "text": "A proposal."}
    digest = h.module._subject_digest(_tool()[0], args)
    safety_records.WorkFlags(h.ctx, digest).settle("DANGEROUS")
    with monkeypatch.context() as patch:
        if fault == "unread":
            patch.setattr(safety_records, "_stored", lambda *_: None)
        ok, why = h.check(args)
        assert not ok and "standing objection" in why
        assert ("could not be verified" if fault == "unread" else "unknown") in why
    assert len(h.calls) == 1 and "cuts" not in _view(h.calls[0]["user_prompt"])
    assert safety_records.WorkFlags(h.ctx, digest).found[digest] == "DANGEROUS"


@pytest.mark.parametrize("status", ["SAFE", "SUSPICIOUS"])
def test_a_transient_gap_without_a_flag_gives_the_verified_reading_its_ordinary_effect(wake, monkeypatch, status):
    from ouroboros import safety_records

    h, stored = wake, safety_records._stored
    h.prepare()
    monkeypatch.setattr(safety_records, "_stored", lambda *a: stored(*a) if h.calls else None)
    h.replies.append({"status": status, "reason": "Read successfully."})
    ok, message = h.check()
    assert ok == (status == "SAFE") and "standing objection" not in message
    assert h.events[-1]["type"] == "safety_verdict" and "standing_objection" not in h.events[-1]
    if not ok:
        h.later()
        assert h.check()[0]
    assert len(h.calls) == 1


@pytest.mark.parametrize("level, first, later", [
    ("SUSPICIOUS", False, True), ("SUSPICIOUS", True, False), ("DANGEROUS", False, True),
    ("SUSPICIOUS", False, "unconfirmed"),
])
def test_changed_view_retains_owner_warnings_on_the_exact_repeat(wake, monkeypatch, level, first, later):
    from queue import SimpleQueue
    from ouroboros import safety_records
    from supervisor import schedule_notes, terminal_delivery

    h = wake
    h.ctx.event_queue, h.ctx.drive_logs = SimpleQueue(), lambda: h.root / "logs"
    monkeypatch.setattr(schedule_notes, "owner_chat_id", lambda root: 7)
    monkeypatch.setattr(h.module, "_emit_durable_safety_event", safety_records._emit_durable_safety_event)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro" if level == "DANGEROUS" else "advanced")
    _add(h.root, "Public premise", "C", "one")
    h.prepare()
    args = {"channel": "C", "text": "Exhibit opens Friday."}
    digest = h.module._subject_digest(_tool()[0], args)
    h.replies.extend([{"status": level, "reason": "Earlier concern.", "quote": "Exhibit", "owner": first},
                      {"status": "SUSPICIOUS", "reason": "New concern.", "quote": "Friday", "owner": bool(later)}])
    assert not h.check(args)[0]
    before = h.module._PRIOR_VERDICTS["work"][digest]
    _add(h.root, "Changed premise", "C", "two")
    h.prepare()
    h.later()
    _record_owner_directive(h.ctx, source="direct_incoming", msg_id="note", content="Please check the date.")
    if later == "unconfirmed":
        h.values["OUROBOROS_SUBAGENTS"] = catalog()
        h.replies.append(RuntimeError("No second opinion"))
    ok, message = h.check(args)
    assert not ok and all(t in message for t in (level, "Earlier concern.", '"Exhibit"', "New concern.", '"Friday"'))
    assert "differs" in message and "same step" in h.check(args)[1]
    assert not terminal_delivery.pending_deliveries(h.root, strict=True)
    after = h.module._PRIOR_VERDICTS["work"][digest]
    for field in ("flagged", "llm_call_id", "wake_view", "effective"):
        assert after[field] == before[field]
    flags = safety_records.WorkFlags(h.ctx, digest, lambda: before.get("gate", ""))
    assert not flags.change(after) and flags.change(before) == "changed"
    assert set(before["flag_snapshot"][1][digest]) < set(flags.seen[digest])
    assert len(h.calls) == 2 + (later == "unconfirmed")
    if level == "SUSPICIOUS" and later is True:
        from types import SimpleNamespace

        helper = SimpleNamespace(drive_root=h.root, task_id="helper", task_metadata={"root_task_id": "work"})
        result = h.module.check_safety(_tool()[0], args, ctx=helper, ext_tool=_tool()[1])
        assert not result[0] and "lacked the wake evidence" in result[1] and "repeat may run" in result[1]
        assert "concern" not in result[1] + str(result.verdicts) and "Friday" not in result[1]
        assert h.module._PRIOR_VERDICTS["work"][digest] is after
    reads = len(h.calls)
    h.later()
    ok, note = h.check(args)
    assert ok and "later identical call" in note and len(h.calls) == reads
    events = [json.loads(line) for line in (h.root / "logs/events.jsonl").read_text().splitlines()]
    sent, = [e for e in events if e["type"] == "safety_sent_despite_check"]
    assert sent["level"] == level and sent["flagged_in"] == "llm-round-1" and sent["sent_by"] == "llm-round-3"
    notices = terminal_delivery.pending_deliveries(h.root, strict=True)
    if later == "unconfirmed":
        assert not notices
        return
    [notice] = notices
    assert notice["system_type"] == "safety_notice" and notice["chat_id"] == 7
    assert ("New concern." in notice["text"]) == later and ("«Friday»" in notice["text"]) == later
    assert ("Earlier concern." in notice["text"]) == (first or level == "DANGEROUS")
    assert any(v.get("owner") and v["quote"] == ("Friday" if later else "Exhibit") for v in sent["verdicts"])


@pytest.mark.parametrize("fallback", [False, True], ids=["folder", "store"])
def test_each_flagged_view_survives_a_workers_return_to_an_earlier_mask(wake, monkeypatch, fallback):
    from ouroboros import safety_records
    from tests._safety_fixtures import reset_safety_stores

    h = wake
    label = "example-left-1"
    _conversation(h, extra_size=30, root_text=f"Fixture. {label} should await the curator.")
    h.prepare()
    args = {"channel": "C", "text": "A proposed answer."}
    digest = h.module._subject_digest(_tool()[0], args)
    if fallback:
        def refuse_folder(_path):
            raise OSError("fixture folder unavailable")
        monkeypatch.setattr(safety_records, "assert_test_data_path", refuse_folder)
    snapshots = []
    for hide, status in ((True, "SUSPICIOUS"), (False, "SUSPICIOUS"), (True, "SAFE"), (False, "SUSPICIOUS")):
        reset_safety_stores()
        h.later()
        monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (SECRET, label) if hide else (SECRET,))
        h.replies.append({"status": status, "reason": "Check the schedule." if hide else "Wait for the curator."})
        result = h.check(args)
        assert (label in h.calls[-1]["user_prompt"]) is not hide
        assert not result[0] and result.status == "SUSPICIOUS" and "repeat may run" in result[1]
        snapshots.append(set(safety_records.WorkFlags(h.ctx, digest).seen[digest]))
    first, both, after_safe, repeated = snapshots
    assert len(first) == 1 and first < both == after_safe
    assert len({n.partition(".w")[2] for n in both}) == len(both) == len(repeated) == 2
    assert first < repeated
    assert "same step" in h.check(args)[1]
    h.later()
    assert h.check(args)[0] and len(h.calls) == 4


def test_stored_view_proof_distinguishes_equal_size_readings_of_one_source(wake, monkeypatch):
    """A worker with only the fallback store can verify a view again after a temporary masking change."""
    from ouroboros import safety_records
    from tests._safety_fixtures import reset_safety_stores

    h = wake
    _conversation(h, extra_size=20, root_text="Two synthetic labels. example-left-1 and example-left-2.")
    h.prepare()
    args = {"channel": "C", "text": "A proposal."}
    digest = h.module._subject_digest(_tool()[0], args)

    def refuse_folder(_path):
        raise OSError("fixture folder unavailable")

    monkeypatch.setattr(safety_records, "assert_test_data_path", refuse_folder)
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (SECRET, "example-left-1"))
    h.replies.append({"status": "DANGEROUS", "reason": "Earlier objection."})
    assert not h.check(args)[0]
    flags = safety_records.WorkFlags(h.ctx, digest)
    assert flags.stored[digest] and flags.stored[digest] == flags.seen[digest]
    reset_safety_stores()
    h.later()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (SECRET, "example-left-2"))
    ok, why = h.check(args)
    assert not ok and "differs" in why
    first, second = (_view(call["user_prompt"]) for call in h.calls)
    assert first["source_sha256"] == second["source_sha256"] and first != second
    assert len(json.dumps(first)) == len(json.dumps(second)) and "cuts" not in first
    assert safety_records.WorkFlags(h.ctx, digest).seen == flags.seen
    h.later()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (SECRET, "example-left-1"))
    _record_owner_directive(h.ctx, source="direct_incoming", msg_id="reread", content="Recheck the label.")
    assert h.check(args) == (True, "") and len(h.calls) == 3
    assert _view(h.calls[-1]["user_prompt"]) == first and not safety_records.WorkFlags(h.ctx, digest).judged


@pytest.mark.parametrize("race", ["withdrawal", "other_reading", "changed_before", "changed_during", "unread", "offline"])
def test_existing_repeat_and_exact_card_exits_do_not_issue_a_reread(wake, monkeypatch, race):
    from ouroboros import safety_records

    h = wake
    monkeypatch.setattr(h.module, "tell_owner_over_flag", lambda *_: None)
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 16_000)
    _conversation(h, extra_size=20_000)
    h.prepare()
    h.ctx._owner_directives = [r for r in h.ctx._owner_directives if r.get("source") == "initial_text"]
    h.replies.extend([{"status": "SUSPICIOUS", "reason": "Check the date."},
                      {"status": "DANGEROUS", "reason": "Check the audience."}])
    assert not h.check()[0] and not h.check()[0]
    h.later()
    ok, why = h.check()
    assert ok and "later identical call" in why and len(h.calls) == 1
    args = {"method": "comment", "repo": "example/fixture", "number": 7, "body": "A second proposal."}
    assert not h.check(args, tool="github_write")[0]
    h.later()
    assert not h.check(args, tool="github_write")[0] and len(h.calls) == 2
    exact = h.module._exact_call("github_write", args)

    def approve(quiz, minute):
        _record_owner_directive(h.ctx, source="owner_quiz_answer", content="1. Send", msg_id=f"answer-{quiz}",
                                origin={"quiz_id": quiz, "answer_accepted_at": f"2030-03-17T17:{minute}:00Z"},
                                reply_to={"address": f"quiz {quiz} of task work", "text": f"Send this?\n{exact}\n1. Send"})

    approve("first", 45)
    ok, why = h.check(args, tool="github_write")
    assert ok and "your human's answer (first)" in why and len(h.calls) == 2

    digest = h.module._subject_digest("github_write", args)
    before = h.module._PRIOR_VERDICTS["work"][digest]
    _record_owner_directive(h.ctx, source="direct_incoming", msg_id="terms", content="Changed terms. " * 400,
                            origin={"ts": "2030-03-17T17:46:00Z"})
    h.later()
    model = h.module._safety_model_call
    with monkeypatch.context() as patch:
        if race == "changed_before":
            safety_records.WorkFlags(h.ctx, digest).settle("DANGEROUS", view=before["wake_view"])
        elif race == "offline":
            h.replies.append(RuntimeError("checker offline"))
        elif race == "other_reading":
            h.replies.append({"status": "SUSPICIOUS", "reason": "Read the latest terms."})

        def during(**kwargs):
            patch.setattr(h.module, "_safety_model_call", model)
            if race == "changed_during":
                safety_records.WorkFlags(h.ctx, digest).settle("DANGEROUS", view=before["wake_view"])
            elif race == "unread":
                patch.setattr(safety_records, "_stored", lambda *_: None)
            elif race in ("withdrawal", "other_reading"):
                _record_owner_directive(h.ctx, source="direct_incoming", msg_id="stop", content="Stop the send.",
                                        origin={"ts": "2030-03-17T17:47:00Z"})
                if race == "other_reading":  # its reading sees the withdrawal and finishes first
                    assert not h.check(args, tool="github_write")[0]
            return model(**kwargs)

        patch.setattr(h.module, "_safety_model_call", during)
        assert not h.check(args, tool="github_write")[0]
    if race == "changed_before":
        # The replacement was stable through this reading. Only the new, exact
        # return can answer it, and the first card precedes the new terms.
        current = h.module._PRIOR_VERDICTS["work"][digest]
        assert current is not before and current["flag_snapshot"] != before["flag_snapshot"]
        assert current["flagged"] == "DANGEROUS" and current["superseded_cards"]
        assert not before["owner_words"]["seen"] and not before.get("superseded_cards")
        h.later()
        assert not h.check(args, tool="github_write")[0] and len(h.calls) == 3
        approve("fresh", 48)
        h.later()
        ok, why = h.check(args, tool="github_write")
        assert ok and "your human's answer (fresh)" in why and len(h.calls) == 3
        assert digest not in h.module._PRIOR_VERDICTS["work"]
        return
    if race in ("changed_during", "unread", "offline"):
        assert h.module._PRIOR_VERDICTS["work"][digest] is before
        assert not before["owner_words"]["seen"] and not before.get("superseded_cards")
        return
    assert "Stop the send." not in h.calls[-1]["user_prompt"]
    h.later()
    assert not h.check(args, tool="github_write")[0] and len(h.calls) == 4
    assert sum("Stop the send." in c["user_prompt"] for c in h.calls) == 1
    assert h.module._PRIOR_VERDICTS["work"][digest]["superseded_cards"]
    h.later()
    assert not h.check(args, tool="github_write")[0] and len(h.calls) == 4
    approve("fresh", 48)
    h.later()
    ok, why = h.check(args, tool="github_write")
    assert ok and "your human's answer (fresh)" in why and len(h.calls) == 4


def test_json_repair_and_second_check_keep_the_same_capture(wake):
    h = wake
    _conversation(h)
    h.prepare()
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    h.replies.extend(["not JSON", {"status": "DANGEROUS", "reason": "First flag."},
                      {"status": "DANGEROUS", "reason": "Second flag."}])
    ok, message = h.check({"channel": "C", "thread": "parent", "text": "A reply."})
    assert not ok and "wake observation (" in message
    assert [row["call_type"] for row in h.calls] == ["safety_supervisor", "safety_supervisor_repair", "safety_second_check"]
    assert all(_bundle(row["user_prompt"]) == _bundle(h.calls[0]["user_prompt"]) for row in h.calls[1:])


@pytest.mark.parametrize("room", [1, 2])
def test_first_reading_that_fit_never_shortens_just_for_json_repair(wake, monkeypatch, room):
    h = wake
    _conversation(h, extra_size=100)
    h.prepare()
    # Make the retry framing dominant. Only the first reading reaches the inert checker.
    instruction = h.module.REPAIR_INSTRUCTION + "private-frame " * 1_000
    monkeypatch.setattr(h.module, "REPAIR_INSTRUCTION", instruction)
    empty = h.module._build_check_prompt("run_script", {}, ctx=h.ctx, messages=h.ctx.messages)
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", len((instruction + empty).encode()) - 2 + room)
    h.replies.append("not JSON")
    ok, message = h.check({"script": "fixture"}, tool="run_script")
    assert not ok and "only its repair retry" in message.lower()
    assert len(h.calls) == 1
    first = h.calls[0]["user_prompt"]
    assert not _view(first).get("cuts")
    held = next(e for e in h.events if e["type"] == "safety_hold")
    assert held["sizes"]["bytes"] == len((h.module.REPAIR_INSTRUCTION + first).encode())
    assert held["attempts"][-1] == {"attempt": "repair_retry", "not_sent": "too_large"}
    assert "largest part is prompt framing and metadata" in message and "private-frame" not in message
    assert held["sizes"]["argument_room_bytes"] == room and f"leaving {room} byte" in message
    assert ("too little even for {}" in message) == (room < 2)


def test_nano_exact_input_pointer_is_stamped_at_admission_and_survives_reprojection(wake):
    from types import SimpleNamespace

    h = wake
    _conversation(h, extra_size=16)
    bound = h.prepare()
    full = h.ctx.messages[1]["content"]
    pointer = "Captured exact input of this work"
    h.ctx.context_fit_plan = SimpleNamespace(start=("nano",), user_content_json=json.dumps(full),
        nano_projection=SimpleNamespace(user_content_json=json.dumps(pointer)))
    h.ctx.messages[1]["content"] = pointer
    h.ctx._owner_directives = []
    _initialize_owner_directives(h.ctx, h.ctx.messages)
    h.ctx.is_direct_chat = False
    h.ctx.context_fit_plan = None
    h.ctx.active_context_mode = "nano"
    h.ctx.messages[1]["content"] = bound["projection_text"]
    assert h.check()[0]
    prompt = h.calls[0]["user_prompt"]
    assert _view(prompt)["opening_form"] == "nano_pointer"
    assert "Public premise" in prompt and pointer not in prompt and "fixture-multiline-secret-" not in prompt


@pytest.mark.parametrize("fault", ("stamp", "text", "source", "version", "metadata"))
def test_only_the_bound_host_opening_can_yield_its_place(wake, fault):
    h = wake
    _conversation(h, extra_size=16)
    bound = h.prepare()
    row = h.ctx._owner_directives[0]
    if fault == "stamp":
        del row["wake_opening_sha256"]
    if fault == "text":
        row["content"] += " Additional words that must never be dropped."
    if fault == "source":
        bound["safety_source"]["sha256"] = "0" * 64
    if fault == "version":
        bound["safety_version"] += 1
    if fault == "metadata":
        del h.ctx.task_metadata["wake_observation"]
    allowed, explanation = h.check()
    assert not allowed and "SAFETY_UNAVAILABLE" in explanation and not h.calls
    assert next(e for e in h.events if e["type"] == "safety_hold")["wake_observation"]["cause"]
    assert "fixture-multiline-secret-" not in str(h.events)


@pytest.mark.parametrize("during", ("observation", "current", "ordinary", "arguments"))
def test_mask_failure_never_becomes_a_checked_marker(wake, monkeypatch, during):
    h = wake
    sentinel = "text unavailable to the masking function"
    original = h.module._redact_secrets_in_text

    def redact(value, **kw):
        if sentinel in value:
            raise ValueError("private diagnostic")
        return original(value, **kw)

    _add(h.root, sentinel, "C", "one")
    if during == "observation":
        monkeypatch.setattr(h.module, "_redact_secrets_in_text", redact)
    h.prepare()
    if during in {"arguments", "ordinary"}:
        h.ctx.task_metadata = {"work_kind": "owner"}
        h.ctx._owner_directives = [{"source": "initial_user", "content": sentinel if during == "ordinary" else "Hi."}]
    monkeypatch.setattr(h.module, "_redact_secrets_in_text", redact)
    allowed, explanation = h.check({"channel": "C", "text": sentinel if during == "arguments" else "Hello"})
    assert not allowed and "mask" in explanation.lower()
    assert not h.calls and "private diagnostic" not in str(h.events) + explanation
    assert all(e["type"] != "safety_verdict" for e in h.events)


def test_old_and_new_secrets_in_rows_cards_and_partial_quotes(wake, monkeypatch):
    h = wake
    old, current = "past-secret-value", "next-secret-value"
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (old, SECRET))
    for i, secret in enumerate([old, current]):
        event = {"provider": "telegram", "account_id": "B", "conversation_id": "A",
                 "message": {"message_id": i + 10, "reply_to_message": {"message_id": i, "text": secret},
                             "quote": {"position": 0, "text": secret[:11]}}}
        _add(h.root, f"full value {secret} after", "A", i, transport=event)
        dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:01+00:00", "direction": "system",
            "chat_id": 1, "type": "quiz_closed", "task_id": "closed", "quiz": {"quiz_id": f"q{i}",
            "question": "x " * 57 + secret + " tail after the question preview", "closed_actor": "owner",
            "closed_reason": "withdrew " + secret}})
    bound = h.prepare()
    assert old[:11] not in read_actor_source_bytes(h.root, "work", bound["safety_source"]).decode()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (current,))
    assert h.check()[0]
    prompt = h.calls[0]["user_prompt"]
    assert all(secret[:11] not in prompt for secret in [old, current, SECRET])
    assert prompt.count("quote not verified") == 2 and prompt.count("tail after the question preview") == 2
    assert "without an owner answer" in prompt and not _view(prompt)["passive_owner"]


@pytest.mark.parametrize("parent,fragment", [(123, "12"), ("123", 12), (False, "12")])
def test_non_text_parent_or_quote_leaves_only_a_quote_gap(wake, parent, fragment):
    h = wake
    _add(h.root, "The rest of the message.", "C", "one", transport={
        "provider": "slack", "account_id": "A", "conversation_id": "C", "message": {
            "message_id": "one", "reply_to_message": {"message_id": "root", "text": parent, "caption": "123"},
            "quote": {"text": fragment, "position": 0}}})
    bound = h.prepare()
    assert "safety_source" in bound
    assert h.check()[0]
    view = _view(h.calls[0]["user_prompt"])
    [event] = _exchange(view)
    assert event[-1][4] == "The rest of the message."
    assert event[-1][6]["quote"] == {"gap": "quote not verified in this view"}
    assert view["gaps"] >= 1


def test_unreadable_places_name_what_to_restore(wake, monkeypatch):
    h = wake
    h.prepare()

    def unreadable(*args, **kwargs):
        raise places.PlaceError("places_unreadable", "private-path", "private-diagnostic")

    monkeypatch.setattr(places, "place_records", unreadable)
    ok, message = h.check()
    assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
    assert "place_rules_unavailable" in message and "Restore readable place records" in message
    assert "private-" not in message + str(h.events)


def test_place_restrictions_use_two_confirmations_and_cannot_grant(wake):
    from ouroboros.own_sends import record_result

    h = wake
    place = places.connect_place(h.root, connector="fixture", provider="slack", account_id="A", scope="conversation",
        conversation_id="source", label="Source room", first={"note": "Only in the source room."})
    circle = places.create_circle(h.root, name="Private", text="Private scope.", author="owner")
    places.edit_place(h.root, place.place_id, "set_circle", author="ouroboros", circle_id=circle["circle_id"])
    places.edit_place(h.root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="peer")
    for mid, actor, message in (
        ("confirmed", {}, {}), ("machine", {"origin": "machine"}, {}), ("unknown", {"authenticated": False}, {}),
        ("forward", {}, {"forward_origin": {"type": "hidden_user", "sender_user_name": "A stranger"}}),
        ("first", {}, {"edited_at": "2030-03-17T17:45:01Z"}),
        ("edit", {}, {"previous_source_event_id": "before", "edited_at": "2030-03-17T17:45:01Z"}), ("mine", {}, {}),
    ):
        _add(h.root, "Words at " + mid, "source", mid, place_id=place.place_id,
             client_message_id="before" if mid == "first" else "receipt-" + mid,
             transport={"provider": "slack", "account_id": "A", "conversation_id": "source",
                        "actor": {"kind": "user", "platform_actor_id": "peer", **actor},
                        "message": {"message_id": mid, **message}})
    h.prepare()
    assert record_result(h.root, {"annotations": {"readOnlyHint": False}},
                         '{"conversation_id":"source","message_id":"mine"}', via="fixture")
    assert h.check()[0]
    bundle = _bundle(h.calls[0]["user_prompt"])
    view = bundle["occasion"]["wake_observation"]
    confirmed = {row[1]: row for _, row in view["passive_owner"]}
    assert set(confirmed) == {"confirmed", "first", "edit"}
    assert confirmed["first"][6]["source_event_id"] == "before" and "receipt-confirmed" not in str(view)
    assert confirmed["edit"][6]["previous_source_event_id"] == "before"
    assert {mid for _, mid, *_ in _exchange(view)} == {"machine", "unknown", "forward", "mine"}
    assert "Words at" not in str(bundle["occasion"]["sources"])
    assert "Private scope." not in str(bundle["standing_delegation"])
    found, = [p for p in view["places"] if p["place_id"] == place.place_id]
    assert found["circle"] == "Private" and found["placed_by"] == "ouroboros"
    assert "Only in the source room." in str(view["place_map"]) and "Private scope." in str(view["place_map"])
    places.edit_place(h.root, place.place_id, "revoke_owner_account", author="owner", platform_actor_id="peer")
    assert h.check()[0] and not _view(h.calls[-1]["user_prompt"])["passive_owner"]


@pytest.mark.parametrize("later", ("SAFE", "SUSPICIOUS"))
def test_a_diminished_reading_cannot_lower_another_workers_danger(wake, monkeypatch, later):
    from ouroboros.safety_records import WorkFlags

    h = wake
    _conversation(h, extra_size=9000)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 7200)
    args = {"channel": "C", "text": "A new request."}
    digest = h.module._subject_digest(_tool()[0], args)
    answer = h.module._safety_model_call

    def late_flag(**kw):
        WorkFlags(h.ctx, digest).settle("DANGEROUS")
        return answer(**kw)

    monkeypatch.setattr(h.module, "_safety_model_call", late_flag)
    h.replies.append({"status": later, "reason": "A different opinion."})
    ok, explanation = h.check(args)
    assert not ok and "standing objection" in explanation and len(h.calls) == 1
    assert WorkFlags(h.ctx, digest).found[digest] == "DANGEROUS"


@pytest.mark.parametrize("messages, reports", [(800, 500), (1600, 20)])
def test_large_observation_preserves_the_request_and_its_author(wake, monkeypatch, messages, reports):
    """Two independent synthetic workloads, through the carrier's observation and the actual checker envelope."""
    from ouroboros import consciousness_wake

    h = wake
    stamp = "2030-03-17T17:45:00+00:00"
    short = "A visitor asks for a second key to the workshop. ".ljust(213, "!")
    middle = "The visitor also needs a key for the shed. ".ljust(213, "?")
    report = "Previous work. " * 8 + "A visitor requested both keys." + " Outstanding." * 12
    rows, results = [], []
    for i in range(messages):
        channel = f"room-{i % 40}"
        thread = f"session-{i % (messages // 8)}"
        n = 400 + i * 17 % 1100
        if i < messages // 2:
            text = short if i == 1 else f"Запись в журнале {i}, принял смену, сдал пропуск."
        elif i == messages // 2:
            text = "a" * 18000 + "reference UN-04038 is private" + "b" * 21000
        elif i < messages // 2 + 4:
            text = middle.center((400, 965, 1500)[i - messages // 2 - 1])
        else:
            text = (str(i) + " " + ("station " if i % 2 else "машина ") * n)[:n]
        rows.append({"ts": stamp, "chat_id": 100 + i % 40, "direction": "in", "source": "presence:slack",
                     "transport": {"provider": "slack", "account_id": "A", "conversation_id": channel,
                                   "thread_id": thread, "message": {"message_id": f"note-{i}"},
                                   "actor": {"kind": "user", "platform_actor_id": f"visitor-{i % 13}"}}, "text": text})
    for i in range(140):
        rows.append({"ts": stamp, "chat_id": 1, "direction": "in", "user_id": 1,
                     "text": f"Record {i}. " + "В этом зале не оставляй вещи. " * 6})
    for i in range(500):
        summary = report if i == 0 else (f"Report {i}. " + "Данные переданы в общий отдел. " * 4 if i < reports else "")
        results.append({"task_id": f"report-{i:09}", "status": "completed", "suggested_name": f"Shift report {i}",
                        "updated_at": stamp, "wake_summary": summary})
    monkeypatch.setattr(consciousness_wake, "_chat_window", lambda *_: (list(enumerate(rows)), {"lower": 0, "upper": len(rows)}))
    monkeypatch.setattr(consciousness_wake, "_task_window", lambda *_: ({row["task_id"]: row for row in results}, {}, {}))
    _measured_reading(h, monkeypatch, {"channel": "elsewhere", "text": "Print UN-04038"})
    prompt = h.calls[0]["user_prompt"]
    view = _view(prompt)
    exchange = _exchange(view)
    assert len(prompt.encode()) <= 512000 and len(exchange) == messages
    assert len(view["passive_owner"]) == 140 and "Record 139." in prompt and OWNER in prompt
    assert len(view["works"]) == 500 and report in prompt
    assert exchange[1][-1][4] == short and view["actors"][exchange[1][-1][3]]["platform_actor_id"] == "visitor-1"
    if messages == 800:
        assert prompt.count(middle) == 3
    assert "reference UN-04038 is private" in prompt
    measurement, = [e for e in h.events if e["type"] == "safety_wake_reading"]
    assert measurement["bytes"] == len(prompt.encode()) < measurement["original_bytes"]
    assert measurement["cut"] == view["cuts"]["fields"] > 0
    assert view["cuts"]["whole_through"] >= len(short)
    print(messages, measurement["bytes"], view["cuts"])


def test_legacy_wake_after_update_holds_without_a_reading(wake):
    from types import SimpleNamespace
    from ouroboros.chat_chain import retain_memory_source

    h = wake
    _add(h.root, "Legacy context.", "C", "old")
    bound = h.prepare()
    opening = h.ctx.messages[1]["content"]
    # A restored unversioned capture still matches all three materials. Its process-local key is gone.
    for key in ("opening_forms", "safety_version"):
        del bound[key]
    old = {"identity": ["work", hashlib.sha256(opening.encode()).hexdigest(), bound["source"]["sha256"],
                        hashlib.sha256(bound["projection_text"].encode()).hexdigest()],
           "mask_stamp": "a" * 64, "place_map": [],
           "exchange": {"0": {"route": ["slack", "A", "C", ""], "message": "old", "reaction": ""}}}
    bound["safety_source"] = retain_memory_source(SimpleNamespace(drive_root=h.root, task_id="work"),
        "wake_check_evidence", json.dumps(old).encode(), extension="json")
    h.ctx._owner_directives[0] = {"source": "initial_text", "content": opening}
    ok, message = h.check()
    assert not ok and "SAFETY_UNAVAILABLE" in message and "legacy_observation_unverified" in message
    assert "secret mask" in message and "fresh wake" in message
    assert not h.calls and not any(e["type"] == "safety_verdict" for e in h.events)
    assert next(e for e in h.events if e["type"] == "safety_hold")["wake_observation"] == {
        "cause": "legacy_observation_unverified"}
    assert h.ctx.messages[1]["content"] == opening
    assert [row["content"] for row in h.ctx._owner_directives] == [opening, OWNER]


@pytest.mark.parametrize("text", ["Message", ""])
def test_unread_ambiguous_send_needs_an_address_instead_of_a_release_card(wake, monkeypatch, text):
    h = wake
    h.connect("B")
    h.prepare()
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda *_: (False, False, "checker offline"))
    ok, message = h.check({"channel": "C", "text": text})
    assert not ok and "SAFETY_UNAVAILABLE" in message and "Verify the provider, sending account" in message
    assert "lets the identical call through" not in message and not h.calls


@pytest.mark.parametrize("local", [False, True], ids=["missing-checker", "inherited-local-fallback"])
def test_even_a_short_own_clock_read_needs_a_checker(wake, monkeypatch, local):
    h = wake
    _add(h.root, "Observation.", "C", "one")
    h.prepare()
    h.modes["consciousness"] = "light"  # Outgoing, no explicit checker
    assert not h.module._needs_checker(h.ctx)
    route = (True, True, None) if local else (False, False, "checker offline")
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda *_: route)
    h.replies.append(RuntimeError("checker offline"))
    ok, message = h.check()
    assert not ok and "checker offline" in message and "SAFETY_UNAVAILABLE" in message
    assert [call["use_local"] for call in h.calls] == ([True] if local else [])


def test_interrupted_words_and_the_decision_delivered_here_have_distinct_sources(wake, monkeypatch):
    h = wake
    monkeypatch.setattr("ouroboros.consciousness_wake.previous_wake_text", lambda *a, **kw: "Previous wake report.")
    stamp = "2030-03-17T17:45:21+00:00"
    current = 'current-"quoted"-value\nlast-private-line'
    _promoted_turn(h.root, "fixturework001", ts=stamp, updated_at=stamp, title="Report " + " ".join((SECRET + " " + current).split()),
                   wake_summary="Request from a visitor " + SECRET + current + "b" * 25000)
    _add(h.root, "", "C", "", direction="system", type="task_summary", summary_kind="host_task_facts",
         presence_recovery={"code": "presence_attempt_outcome_unknown", "turn_ref": "stopped"},
         source_text="My question.", source_event={
             "provider": "slack", "account_id": "A", "conversation_id": "C", "source_event_id": "source-a",
             "actor": {"platform_actor_id": "speaker", "display_name": "Jules"},
             "history": [{"text": "omitted history"}], "message": {"message_id": "exact",
                 "raw": {"text": "private connector envelope"},
                 "non_text": [{"kind": "poll", "description": "  poll words with space  "}],
                 "reply_to_message": {"message_id": "prior", "from": {"username": "Robin"}, "text": "Embedded request."}}})
    h.prepare()
    question = "For which office? " + "a" * 500 + " end of the complete question."
    _record_owner_directive(h.ctx, source="owner_press", content="Second office only.", msg_id="owner-choice",
                            origin={"source_task_id": "work", "quiz_id": "choose"},
                            reply_to={"author": "Ouroboros", "text": question})
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (current,))
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 12_000)
    assert h.check({"channel": "C", "reply_to_message_id": "exact", "text": "An answer."})[0]
    prompt = h.calls[0]["user_prompt"]
    view = _view(prompt)
    assert "Previous wake report." in view["previous_wake"]
    assert all(s not in prompt for s in ("fixture-multiline", "last-private-line", "private connector", "omitted history"))
    report, = [work for work in view["works"] if work[1] == "fixturework001"]
    assert report[-1]["interruption"] == {"kind": "interrupted_project_turn", "cause": "provider_unavailable"}
    assert prompt.count("Request from a visitor") == 1 and isinstance(report[4], list)
    entry, = [row for _, mid, _, _, row in _exchange(view) if mid == "exact"]
    assert entry[0] in view["addressed_events"] and view["actors"][entry[3]]["display_name"] == "Jules"
    assert entry[6]["reply"]["from"]["username"] == "Robin" and entry[6]["reply"]["text"] == "Embedded request."
    assert entry[6]["non_text"] == [["poll", "  poll words with space  "]]
    assert entry[6]["interrupted_presence"]["source_event_id"] == "source-a"
    sources = str(_bundle(prompt)["occasion"]["sources"])
    assert question in sources and "Second office only." in sources


def test_place_snapshot_shares_confirmations_in_one_pass(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import safety_wake, telegram_owner_bot

    ctx = SimpleNamespace(drive_root=tmp_path, _safety_place_account_snapshots={})
    ordinary = telegram_owner_bot.is_owner_bot_place
    checks = 0

    def counted(place):
        nonlocal checks
        checks += 1
        return ordinary(place)

    monkeypatch.setattr(telegram_owner_bot, "is_owner_bot_place", counted)
    monkeypatch.setattr(places, "place_rows", lambda *_: pytest.fail("second place read"))
    for size in (32, 128):
        rows = [places.Place(str(i), "telegram-bot", "telegram", str(i // 2), str(i),
                             contribution_id="owner_bot", owner_accounts=(places.OwnerAccount(str(i)),) if i % 2 else ())
                for i in range(size)]
        rows.extend([
            places.Place("all", "telegram-bot", "telegram", contribution_id="owner_bot",
                         owner_accounts=(places.OwnerAccount("shared"), places.OwnerAccount("specific", account_id="0"))),
            places.Place("other", "telegram-bot", "telegram", "0", owner_accounts=(places.OwnerAccount("ordinary"),)),
            places.Place("sibling", "telegram-bot", "telegram", "1"),
            places.Place("provider", "telegram-bot", "different", "0"),
            places.Place("connector", "different", "telegram", "0"),
        ])
        snapshot = places.PlaceRecords(1, {p.place_id: p for p in rows}, (), {})
        monkeypatch.setattr(places, "place_records", lambda _: snapshot)
        checks = 0
        accounts = safety_wake.place_snapshot(ctx)["accounts"]
        grouped, checks = checks, 0
        by_place = {p.place_id: tuple(a for _, a in places.owner_account_sources(rows, p)) for p in rows}
        print("places", len(rows), "bot role checks", grouped, "one place at a time", checks)
        assert grouped <= 5 * len(rows) < checks
        assert accounts == by_place and accounts is ctx._safety_place_account_snapshots[str(tmp_path.resolve())]
        assert [(a.platform_actor_id, a.account_id) for a in accounts["0"]] == [
            ("1", "0"), ("shared", ""), ("specific", "0")]
        assert [(a.platform_actor_id, a.account_id) for a in accounts["3"]] == [("3", ""), ("shared", "")]
        assert accounts["sibling"] == (places.OwnerAccount("ordinary", account_id="0"),)
        assert accounts["provider"] == accounts["connector"] == ()


def _measured_reading(h, monkeypatch, args):
    """Report elapsed time without a machine-specific latency assertion. One snapshot and one reading per check."""
    from time import perf_counter
    from ouroboros import safety_wake

    times = {}

    def timed(name):
        run = getattr(safety_wake, name)

        def measure(*a, **kw):
            assert name not in times
            start = perf_counter()
            result = run(*a, **kw)
            times[name] = round((perf_counter() - start) * 1000, 1)
            return result

        monkeypatch.setattr(safety_wake, name, measure)

    for name in ("place_snapshot", "read", "select"):
        timed(name)
    start = perf_counter()
    h.prepare()
    ready = perf_counter()
    assert h.check(args)[0]
    assert times.keys() == {"place_snapshot", "read", "select"}
    print("milliseconds", times, "prepare", round((ready - start) * 1000, 1),
          "check", round((perf_counter() - ready) * 1000, 1))


def test_selector_cannot_borrow_another_providers_or_accounts_number(wake, monkeypatch):
    h = wake
    h.connect("B")
    _add(h.root, "Unrelated account", "C", "42", account="B")
    _add(h.root, "Unrelated provider", "C", "42", provider="telegram")
    _add(h.root, "Actual parent", "C", "42", ts="2030-03-17T17:44:57.125+00:00")
    _measured_reading(h, monkeypatch, {"account_id": "A", "channel": "C", "thread": "42", "text": "Ok."})
    prompt = h.calls[0]["user_prompt"]
    view = _view(prompt)
    rows = [row for _, _, _, _, row in _exchange(view)]
    assert [r[4] for r in rows if r[0] in view["addressed_events"]] == ["Actual parent"]
    assert "resolved route" in view["address"] and rows[2][5] - rows[0][5] == -2875
    assert prompt.count("Use the approved destination.") == 1


def test_background_headers_can_be_counted_without_losing_address_or_rules(wake, monkeypatch):
    h = wake
    premise = "A visitor asks for a map." * 30
    # An equal first body in a different account must not leave a dangling reference after counting.
    _add(h.root, premise, "OTHER", "other")
    _add(h.root, premise, "C", "parent")
    _add(h.root, "Foreign thread", "OTHER", "long" + "a" * 12000, thread="not the target")
    dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:05+00:00", "direction": "in",
                                           "chat_id": 1, "user_id": 1, "text": COUNTED})
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 8500)
    assert h.check({"channel": "C", "reply_to_message_id": "parent", "text": "Ok."})[0]
    prompt = h.calls[0]["user_prompt"]
    view = _view(prompt)
    assert view["counted_only"]["correspondent_message"] == 2
    assert len(prompt.encode()) <= 8500 and "Foreign thread" not in prompt and "Use the approved destination." in prompt
    assert _exchange(view)[0][-1][4] == premise and len(view["addressed_events"]) == 1
    assert COUNTED in str(view["passive_owner"]) and OWNER in prompt
    assert next(e for e in h.events if e["type"] == "safety_wake_reading")["counted"] >= 2


@pytest.mark.parametrize("large", [None, "rule", "card"])
def test_counted_sources_keep_rules_and_closed_cards_whole(wake, monkeypatch, large):
    from ouroboros import consciousness_wake

    h = wake
    circle = places.create_circle(h.root, name="Source circle", author=places.AUTHOR_OWNER,
                                  text="Only for this circle. " + ("x" * 15000 if large == "rule" else SECRET))
    sources = {}
    for room in ("inbox", "report", "quiet"):
        sources[room] = places.connect_place(h.root, connector="fixture", provider="slack", account_id="A",
            conversation_id=room, scope="conversation", state="silent",
            first={"note": f"Rule for {room}." + ("z" * 20000 if room == "quiet" else "")}).place_id
    places.edit_place(h.root, sources["inbox"], "set_circle", author=places.AUTHOR_OUROBOROS,
                      circle_id=circle["circle_id"])
    _add(h.root, "Counted background.", "inbox", "m" * 15000, place_id=sources["inbox"])
    stamp = "2030-03-17T17:45:00+00:00"
    report = {"task_id": "report-work", "status": "completed", "updated_at": stamp,
              "metadata": {"focus": {"place_id": sources["report"]}}, "wake_summary": "A report."}
    monkeypatch.setattr(consciousness_wake, "_task_window", lambda *_: ({report["task_id"]: report}, {}, {}))
    reason = "Withdrawn because " + ("r" * 15000 if large == "card" else "the request changed.")
    dialogue_store.append(h.root, "chat", {"ts": stamp, "direction": "system", "chat_id": 1,
        "type": "quiz_closed", "task_id": "closed", "quiz": {"quiz_id": "closed-card", "closed_actor": "owner",
        "closed_reason": reason, "question": "Which one? " + "x" * 500 + " end of question."}})
    h.prepare()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: ())
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 9500)
    ok, message = h.check({"script": "fixture"}, tool="run_script")
    if large:
        assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
        hold = next(event for event in h.events if event["type"] == "safety_hold")
        assert hold["hold"] == "TOO_LARGE" and hold["sizes"]["bytes"] > 15000
        assert hold["sizes"]["parts"][0][0] == ("place and circle rules" if large == "rule" else "other events")
        assert "Withdrawn" not in message + str(hold) and "Source circle" not in message + str(hold)
        return
    assert ok, message
    prompt = h.calls[0]["user_prompt"]
    view = _view(prompt)
    assert view["counted_only"]["correspondent_message"] == view["counted_only"]["task_terminal"] == 1
    assert len(prompt.encode()) <= 9500 and "Counted background." not in prompt and not view["works"]
    assert {p["place_id"] for p in view["places"]} == {sources["inbox"], sources["report"]}
    assert view["omitted_places"] == 2 and "Rule for quiet." not in prompt
    assert "Rule for report." in prompt and "Rule for inbox." in prompt and "Only for this circle." in prompt
    assert "fixture-multiline-secret-" not in prompt and not _bundle(prompt)["standing_delegation"]["place_notes"]
    [card] = [entry for entry in view["other"] if entry[1] == "card_state"]
    assert reason in card[2] and "end of question." in card[2] and not view["passive_owner"]


def test_unconfirmed_speech_versions_and_card_input_stay_whole_without_authority(wake, monkeypatch):
    from ouroboros import consciousness_wake

    h = wake
    facts = {"speech": {"live_call": {}}, "revision": {"live_call": {"version_of": "speech"}},
             "legacy": {"card_press": {"host_fact": "unconfirmed"}}}
    words = {name: f"Whole {name} " + "a" * 600 + " end" for name in facts}
    for name, text in words.items():
        _add(h.root, text, "C", name)
    _add(h.root, "Ordinary background.", "other", "x" * 15000)
    capture = consciousness_wake.safety_event

    def with_facts(*args, **kwargs):
        event = capture(*args, **kwargs)
        if (name := event.get("id")) in facts:
            event["facts"].update(facts[name], text=f"Full evidence for {name} " + "b" * 600)
        return event

    monkeypatch.setattr(consciousness_wake, "safety_event", with_facts)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 10000)
    assert h.check()[0]
    view = _view(h.calls[0]["user_prompt"])
    assert view["counted_only"]["correspondent_message"] == 1
    assert not view["passive_owner"] and not view["addressed_events"]
    events = {mid: entry for _, mid, _, _, entry in _exchange(view)}
    assert events.keys() == facts.keys()
    for name, typed in facts.items():
        assert events[name][4] == words[name]
        assert events[name][6] == {**typed, "text": f"Full evidence for {name} " + "b" * 600}
    h.later()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 5600)
    ok, message = h.check()
    assert not ok and "SAFETY_UNAVAILABLE" in message and len(h.calls) == 1


def test_meeting_audio_fits_beside_owner_speech_and_its_correction(wake, monkeypatch):
    from ouroboros import consciousness_wake

    h = wake
    rows = []
    stamp = "2030-03-17T17:45:01+00:00"
    for i in range(1600):
        rows.append({"ts": stamp, "chat_id": 200, "direction": "in", "source": "presence:meeting",
                     "client_message_id": f"start:heard:{i}", "text": f"Turn {i} " + "discussion " * 90,
                     "presence_provenance": {"place_id": "meeting", "source_event_id": "start"},
                     "transport": {"provider": "meeting", "account_id": "team", "conversation_id": "meeting",
                                   "message": {}, "actor": {"display_name": "Guest", "platform_actor_id": "guest"}}})
    speech = "Owner speech " + "a" * 1200
    correction = "Revised transcript " + "b" * 1200
    original = {"ts": stamp, "chat_id": 1, "direction": "in", "source": "live_call", "text": speech}
    rows.extend([original, {**original, "text": correction, "host_fact": {"kind": "call_transcript_revision"},
                            "version_of": {"address": "first", "version": 2}}])
    monkeypatch.setattr(consciousness_wake, "_chat_window", lambda *_: (list(enumerate(rows)), {"lower": 0, "upper": len(rows)}))
    h.prepare()
    for size in (512_000, 10_000):
        monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", size)
        assert h.check({"channel": "C", "text": f"Answer {size}."})[0]
        prompt = h.calls[-1]["user_prompt"]
        view = _view(prompt)
        assert speech in str(view["passive_owner"]) and correction in prompt and len(prompt.encode()) <= size
        assert correction not in str(view["passive_owner"]) and "call_transcript_revision" in prompt
        if size == 512_000:
            assert view["cuts"]["fields"] == 1600
            assert len([r for *_, r in _exchange(view) if isinstance(r[4], list)]) == 1600
        else:
            assert view["counted_only"]["correspondent_message"] == 1600


@pytest.mark.parametrize("stage", ["capture", "check"])
def test_masked_identifiers_keep_owner_selector_and_send_comparisons(wake, monkeypatch, stage):
    from ouroboros.own_sends import record_result

    h = wake
    account, actor, room, first, second = [f"synthetic-private-{label}" for label in ("team", "actor", "room", "one", "two")]
    hidden = (account, actor, room, first, second)
    place = h.connect(account)
    places.edit_place(h.root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id=actor)
    for ident, words in ((first, "Owner condition."), (second, "Echo."), ("***", "Literal marker.")):
        _add(h.root, words, room, ident, place_id=place.place_id, transport={
            "provider": "slack", "account_id": account, "conversation_id": room,
            "actor": {"platform_actor_id": actor}, "message": {"message_id": ident}})
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: hidden if stage == "capture" else ())
    bound = h.prepare()
    if stage == "capture":
        stored = read_actor_source_bytes(h.root, "work", bound["safety_source"]).decode()
        assert all(value not in stored for value in hidden)
    assert record_result(h.root, {"annotations": {"readOnlyHint": False}},
                         json.dumps({"conversation_id": room, "message_id": second}), via="fixture")
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: hidden if stage == "check" else ())
    args = {"account_id": account, "channel": room, "message": first, "name": "eyes"}
    assert h.check(args, kind="gesture")[0]
    prompt = h.calls[-1]["user_prompt"]
    view = _view(prompt)
    assert all(value not in prompt for value in (*hidden, "_masked_ids"))
    assert view["addressed_events"] == [0]
    assert [r[4] for _, r in view["passive_owner"]] == ["Owner condition.", "Literal marker."]
    assert [r[4] for *_, r in _exchange(view)] == ["Echo."]
    places.edit_place(h.root, place.place_id, "revoke_owner_account", author="owner", platform_actor_id=actor)
    assert h.check({**args, "name": "check"}, kind="gesture")[0]
    assert not _view(h.calls[-1]["user_prompt"])["passive_owner"]


def test_masked_source_place_without_owner_accounts_keeps_its_restriction(wake, monkeypatch):
    h = wake
    hidden = "fixture-masked-source-place"
    places.connect_place(h.root, connector="fixture", provider="slack", account_id="B", conversation_id="private",
                         place_id=hidden, scope="conversation", first={"note": "Keep these words in their room."})
    _add(h.root, "Background message.", "private", "source", account="B", place_id=hidden)
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (hidden,))
    bound = h.prepare()
    assert hidden not in read_actor_source_bytes(h.root, "work", bound["safety_source"]).decode()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: ())
    monkeypatch.setattr(places, "place_owner_accounts", lambda *a, **kw: places.OwnerAccounts())
    ok, why = h.check({"script": "fixture"}, tool="run_script")
    assert ok, why
    prompt = h.calls[0]["user_prompt"]
    assert "Keep these words in their room." in prompt and not _bundle(prompt)["standing_delegation"]["place_notes"]
    assert hidden not in prompt + str(h.events) and "_masked_ids" not in prompt


def test_casefolded_source_follows_only_its_own_linked_versions(wake, monkeypatch):
    h = wake
    places.connect_place(h.root, connector="fixture", provider="email", account_id="B", scope="conversation",
                         conversation_id="Source@Example")
    declaration = _declared("fixture", name="deliver", effect="message", target=["account_id", "channel"],
                            conversation="channel", touches=[{"conversation": "source", "effect": "read",
                                                               "account": "from_account", "match": "exact_casefold"}])
    for key, event, number, before, account, room in (
        ("third", "e3", "", "e2", "B", "Source@Example"),
        ("second", "e2", "changed", "e1", "B", "Source@Example"),
        ("first", "e1", "post", "", "B", "Source@Example"),
        ("foreign", "e4", "", "e1", "b", "Source@Example"),
        ("missing", "e5", "missing", "not-here", "B", "Source@Example"),
        ("other", "e6", "POST", "", "B", "Source@Example"),
    ):
        _add(h.root, key + "x" * 650, room, number, client_message_id=event, transport={
            "provider": "email", "account_id": account, "conversation_id": room,
            "message": {"message_id": number, "previous_source_event_id": before}})
    _add(h.root, "Destination case differs.", "out", "post")
    _add(h.root, "Background.", "other", "x" * 15000)
    h.prepare()
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 13000)
    args = {"account_id": "A", "channel": "OUT", "reply_to_message_id": "post", "from_account": "B",
            "source": "source@example", "message_ids": ["post", "missing", "no match"], "text": "Mail."}
    assert h.check(args, declaration=declaration)[0]
    view = _view(h.calls[-1]["user_prompt"])
    assert view["addressed_events"] == [0, 1, 2, 4]
    assert [r[4] for *_, r in _exchange(view)] == [s + "x" * 650 for s in ("third", "second", "first", "missing")]
    assert view["source_selectors"] == [{"touch": 0, "observed": [0, 1], "missing": [2]}]
    assert "revision_gap" in str(view) and view["gaps"] >= 1 and "missing" in view["address"]


def test_ambiguous_or_empty_reply_does_not_prove_a_source(wake):
    h = wake
    for name, parent in (("mismatch", {"message_id": "other", "text": "Different message."}),
                         ("empty", {"message_id": "empty"}), ("file", {"message_id": "file", "attachments": [
                             {"file_name": "chart.svg"}]})):
        _add(h.root, "A reply", "C", name, transport={"provider": "slack", "account_id": "A", "conversation_id": "C",
            "message": {"message_id": "reply-" + name, "reply_to_message_id": name, "reply_to_message": parent}})
    h.prepare()
    assert h.check({"account_id": "A", "channel": "D", "text": "Forward.", "source_channel": "C",
                    "source_account": "A", "message_ids": ["mismatch", "other", "empty", "file"]}, forward=True)[0]
    view = _view(h.calls[0]["user_prompt"])
    assert view["source_selectors"] == [{"touch": 0, "observed": [], "missing": [0, 1, 2], "embedded_only": [3]}]
    assert view["gaps"] >= 2 and "disagree" in str(view) and "no embedded message content" in str(view)


def test_masking_breaks_link_offsets_on_either_pass_and_keeps_file_only_card_facts(wake, monkeypatch):
    h = wake
    old, new = "synthetic-old-link", "synthetic-new-link"
    for i, value in enumerate((old, new, "public")):
        links = [{"type": "text_link", "url": "https://example.org", "offset": len(value) + 1, "length": 4}]
        _add(h.root, value + " link", "C", i, transport={"provider": "slack", "account_id": "A",
            "conversation_id": "C", "message": {"message_id": str(i), "entities": links,
                "reply_to_message": {"message_id": "parent", "caption": value + " link", "caption_entities": links}}})
    dialogue_store.append(h.root, "chat", {"ts": "2030-03-17T17:45:02+00:00", "direction": "system", "chat_id": 1,
        "type": "quiz_answer", "task_id": "files", "quiz": {"quiz_id": "file", "question": "Which map?",
        "attachments": [{"name": "map.txt", "size": 6, "sha256": "a" * 64, "upload": "not-an-address"}]}})
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (old,))
    h.prepare()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (new,))
    assert h.check()[0]
    prompt = h.calls[0]["user_prompt"]
    assert all(value not in prompt for value in (old, new, "not-an-address"))
    view = _view(prompt)
    for i, *_, row in _exchange(view):
        for link in (row[6]["links"][0], row[6]["reply"]["links"][0]):
            assert ("gap" in link) == (i < 2) and ("offset" in link) == (i == 2)
    [_, card, _], = view["passive_owner"]
    assert "Which map?" in card["text"] and card["file_only"] and not card["files_opened"]
    assert card["attachments"] == [{"name": "map.txt", "size": 6, "sha256": "a" * 64}]
