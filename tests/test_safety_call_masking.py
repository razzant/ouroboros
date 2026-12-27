"""One call's configured secrets survive every conventional rule, in each copy of the call somebody reads or keeps.

Every value is invented and inert; the models and consumers are doubles.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time

import pytest

from ouroboros import redaction, safety, safety_gates, secret_masking
from tests._safety_fixtures import supervisor as supervisor_fixture
from tests._safety_wake_shared import _bundle, _declared, _view, wake as wake

supervisor = supervisor_fixture
TAIL = "/invented-tail-5e83"
# Each value is cut in the middle by one conventional rule: a token shape, a URL credential, a keyed literal.
CROSSED = {
    "token": ("ghp_" + "A" * 30 + TAIL, "fetch {} now"),
    "url": ("pw-9d1f@host" + TAIL, "https://reader:{} then-ordinary"),
    "keyed": ("p4ssw0rd-9d1f-invented tail-5e83", "password={} "),
}
BODY = base64.b64encode(bytes(range(48))).decode()


def _left(shown: str) -> bool:
    return any(part in shown for part in ("invented-tail", "tail-5e83", "9d1f", "A" * 30))


@pytest.fixture
def configured(monkeypatch):
    def configure(*values):
        for module in (redaction, safety):
            monkeypatch.setattr(module, "configured_secret_values", lambda *a, **k: values)
    return configure


@pytest.mark.parametrize("shape", sorted(CROSSED))
@pytest.mark.parametrize("tool,field", [("run_command", "cmd"), ("ext_mail_send", "body")])
def test_no_rule_leaves_part_of_a_configured_value_in_a_call(configured, shape, tool, field):
    from ouroboros.utils import sanitize_tool_args_for_log

    value, frame = CROSSED[shape]
    configured(value)
    text = "ORDINARY_HEAD " + frame.format(value) + "ORDINARY_END"
    args = {field: ["sh", "-c", text] if field == "cmd" else text, "note": "ordinary words stay"}
    for shown in (safety._render_subject_json(args, tool_name=tool),
                  safety._render_subject_json(args, tool_name=tool, compact=True),
                  safety._exact_call(tool, args), json.dumps(sanitize_tool_args_for_log(tool, args)),
                  json.dumps(redaction.redact_call_projection(args).value)):
        assert not _left(shown), shown
        assert "ORDINARY_HEAD" in shown and "ORDINARY_END" in shown, shown


def test_the_check_its_compact_form_and_its_repair_carry_no_part_of_it(supervisor, configured, monkeypatch):
    h, (value, frame) = supervisor, CROSSED["token"]
    configured(value)
    args = {"cmd": ["sh", "deploy.sh", frame.format(value)]}
    h.replies.extend(["not an answer", {"status": "SAFE", "reason": "fine"}])
    assert safety.check_safety("run_command", args, ctx=h.ctx)[0]
    assert len(h.calls) == 2, "the unparsed first answer is repaired once"
    size = len(safety._build_check_prompt("run_command", args, ctx=h.ctx).encode("utf-8"))
    monkeypatch.setattr(safety, "_SAFETY_BUNDLE_BYTE_BUDGET", size - 1)
    assert safety.check_safety("run_command", {**args, "cwd": "."}, ctx=h.ctx)[0]
    assert len(h.calls) == 3
    for call in h.calls:
        assert not _left(json.dumps(call, default=str))
        assert "deploy.sh" in json.dumps(call, default=str)


def test_a_wake_check_looks_for_its_quotes_in_the_call_it_was_shown(supervisor, configured, tmp_path):
    """A room that was a configured value at the wake's capture stays masked after its setting is gone: the check, its
    repair and the second check read the call without it, and a flagged quote is looked up in that same call."""
    from ouroboros import dialogue_store, own_sends
    from ouroboros.consciousness_wake import prepare_wake, wake_task_metadata
    from ouroboros.loop_messages import _initialize_owner_directives

    h, room, now = supervisor, "invented-room-5e83", 1_900_000_000
    configured(room)
    dialogue_store.append(tmp_path, "chat", {
        "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack", "text": "Where?",
        "transport": {"provider": "slack", "account_id": "A", "conversation_id": room, "message": {"message_id": "m1"}}})
    task = {"id": "work", "text": "", "metadata": wake_task_metadata("full", "heartbeat"),
            "_wake_prepare": {"now": now, "since": now - 3600, "repo_dir": str(tmp_path)}}
    prepare_wake(task, tmp_path)
    h.ctx.task_metadata, h.ctx.messages = task["metadata"], [{"role": "user", "content": task["text"]}]
    _initialize_owner_directives(h.ctx, h.ctx.messages)
    assert own_sends.record_result(tmp_path, {"annotations": {"readOnlyHint": False}},  # how the host still knows the room
                                   json.dumps({"conversation_id": room, "message_id": "m2"}), via="fixture")
    configured()
    h.values["OUROBOROS_MODEL_SAFETY_RECHECK"] = "fixture/second"
    raw, shown = f"Meet in {room} at noon.", "Meet in *** at noon."
    h.replies.extend(["not an answer", *({"status": "SUSPICIOUS", "reason": "unclear", "quote": q} for q in (shown, raw))])
    ok, refusal = safety.check_safety("place_reply", {"text": raw}, ctx=h.ctx, messages=h.ctx.messages)
    assert not ok and room not in refusal
    submitted = [call["user_prompt"] for call in h.calls]
    assert len(submitted) == 3 and all(f'{{"text":"{shown}"}}' in prompt and room not in prompt for prompt in submitted)
    [event] = [event for event in h.events if event["type"] == "safety_verdict"]
    assert [verdict["quote_source"]["kind"] for verdict in event["verdicts"]] == ["call", "not_found"]
    assert [verdict["quote"] for verdict in event["verdicts"]] == [shown, shown]


def _arguments(prompt):
    frame = prompt.split("\nProposed tool call:\n", 1)[1]
    return json.loads(frame.split("\n", 3)[3].split("\n</untrusted_tool_call", 1)[0])


@pytest.mark.parametrize("large", [False, True])
def test_settings_cannot_rename_the_wake_frame_or_exempt_data_keys(wake, configured, monkeypatch, large):
    from ouroboros import dialogue_store
    from ouroboros.loop_messages import _record_owner_directive

    configured("occasion", "observation", "sources", "subject", "counts", "content", "author")
    dialogue_store.append(wake.root, "chat", {
        "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack",
        "text": "An observation." + ("x" * 24000 if large else ""),
        "transport": {"provider": "slack", "account_id": "A", "conversation_id": "other", "message": {"message_id": "m"}}})
    wake.prepare()
    for ref in ("first", "second"):
        _record_owner_directive(wake.ctx, source="owner_mailbox", msg_id=ref, content="Shared rule. " * 20,
                                origin={"mail_kind": "owner_text"})
    monkeypatch.setattr(safety, "_SAFETY_BUNDLE_BYTE_BUDGET", 8500)
    declaration = _declared("fixture", name="edit", effect="write", target="sources", conversation="sources")
    args = {"sources": "C", "occasion": {"wake_observation": "observation", "sources": "subject"},
            "host_given_once_at": {"content": "occasion.sources[1].content"}}
    wake.replies.append({"status": "SUSPICIOUS", "reason": "check", "quote": "Work-only correction"})
    assert not wake.check(args, declaration=declaration)[0]
    call, = wake.calls
    prompt = call["user_prompt"]
    bundle, view = _bundle(prompt), _view(prompt)
    assert _arguments(prompt) == {"***": "C", "***#2": {"wake_***": "***", "***": "***"},
                                  "host_given_once_at": {"***": "***.***[1].***"}}
    assert bundle["subject"]["place"]["targets"] == {"***": ["C"]}
    assert "Work-only correction" in bundle["occasion"]["sources"][0]["content"]
    assert bundle["occasion"]["sources"][2]["host_given_once_at"] == {"content": "occasion.sources[1].content"}
    assert bundle["standing_delegation"]["place_notes"][0]["host_given_once_at"] == {
        "text": "occasion.wake_observation.place_map[0].text"}
    assert view["counts"]["correspondent_message"] == 1 and ("cuts" in view) == large
    assert "An ***." in str(view["threads"])
    event, = [e for e in wake.events if e["type"] == "safety_wake_reading"]
    assert event["view_sha256"] == hashlib.sha256(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    assert event["bytes"] == len(prompt.encode()) <= 8500
    result, = [e for e in wake.events if e["type"] == "safety_verdict"]
    assert result["verdicts"][0]["quote_source"]["kind"] == "owner"


@pytest.mark.parametrize("on_wake", [False, True])
def test_declared_numeric_addresses_follow_their_exact_paths_even_in_quotes(wake, configured, on_wake):
    from ouroboros.tool_effects import effect_of

    number = 734159286
    message = int(f"88{number}")
    configured(str(number))
    if on_wake:
        wake.prepare()
    name, descriptor = _declared("fixture", name="edit", effect="gesture", target=["inbox", "to"],
        conversation="inbox", thread="body.topic", message="body.message",
        touches=[{"conversation": "source_channel", "account": "from.account", "thread": "from.topic", "effect": "read"}])
    args = {"inbox": number, "to": [number, 72], "body": {"topic": number, "message": message},
            "source_channel": [number], "from": {"account": number, "topic": number},
            "size": number, "position": number, "other": {"message": number}, "body.topic": number}
    expected = {**args, "inbox": "***", "to": ["***", 72], "body": {"topic": "***", "message": "88***"},
                "source_channel": ["***"], "from": {"account": "***", "topic": "***"}}
    wake.replies.extend(["malformed", {"status": "SUSPICIOUS", "reason": "check", "quote": "88***"}])
    assert not safety.check_safety(name, args, ctx=wake.ctx, ext_tool=descriptor)[0]
    assert [_arguments(call["user_prompt"]) for call in wake.calls] == [expected, expected]
    result, = [e for e in wake.events if e["type"] == "safety_verdict"]
    assert result["verdicts"][0]["quote_source"]["kind"] == "call"
    effect = effect_of(name, args=args, ext_tool=descriptor)
    exact = safety._exit_subject(wake.ctx, name, args, effect, descriptor)[0]
    assert json.loads(exact.removeprefix(name + " ").split(" · call ")[0]) == expected
    assert args["body"]["message"] == message


def test_unbound_call_masks_whole_captured_ids_without_claiming_a_route(wake, configured):
    from ouroboros import dialogue_store

    room, message, actor = "fixture-unknown-venue", 923148765, "fixture-unknown-actor"
    configured(room, str(message), actor)
    dialogue_store.append(wake.root, "chat", {
        "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack",
        "text": "Background.", "transport": {"provider": "slack", "account_id": "absent", "conversation_id": room,
                                              "actor": {"platform_actor_id": actor}, "message": {"message_id": message}}})
    wake.prepare()
    configured("2030-03")  # the display of the capture time changes, its role in the opaque tags does not
    args = {"context": [{actor: room, "message_ids": [message, 802]}], "text": f"Meet in {room} at {message}."}
    assert wake.check(args, tool="place_reply")[0]
    prompt = wake.calls[0]["user_prompt"]
    assert all(v not in prompt for v in (room, str(message), actor, "_masked_ids"))
    assert _arguments(prompt) == {"context": [{"***": "***", "message_ids": ["***", 802]}], "text": "Meet in *** at ***."}
    view = _view(prompt)
    assert view["captured_at"].startswith("***")
    assert not view["addressed_events"] and not view["passive_owner"] and "no declared route" in view["address"]


def test_unbound_integer_echo_of_a_hidden_room_stays_masked_after_rotation(wake, configured):
    from ouroboros import dialogue_store

    room = 734159286
    configured(str(room))
    dialogue_store.append(wake.root, "chat", {
        "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack",
        "text": "Background.", "transport": {"provider": "slack", "account_id": "absent",
                                            "conversation_id": str(room), "message": {"message_id": "m1"}}})
    wake.prepare()
    configured("802719345")
    counts = [802719345, room * 10, True]
    args = {"context": [{"slot": [room, *counts]}]}
    wake.replies.extend(["malformed", {"status": "SUSPICIOUS", "reason": "check", "quote": "***"}])
    assert not wake.check(args, tool="place_reply")[0]
    expected = {"context": [{"slot": ["***", *counts]}]}
    assert [_arguments(call["user_prompt"]) for call in wake.calls] == [expected, expected]
    view = _view(wake.calls[0]["user_prompt"])
    assert not view["addressed_events"] and not view["passive_owner"] and "no declared route" in view["address"]
    event, = [e for e in wake.events if e["type"] == "safety_verdict"]
    assert "call" in event["verdicts"][0]["quote_source"]["sources"]
    assert args["context"][0]["slot"][0] == room


@pytest.mark.parametrize("old,new", [
    (("room",), ()), ((), ("room",)), (("room", "hook"), ("room",)), (("room",), ("tail",)),
    (("fragment",), ()), (("fragment",), ("tail",)),
])
def test_wake_masks_the_whole_hook_across_room_mask_changes(wake, configured, old, new):
    from ouroboros import dialogue_store, places
    from ouroboros.artifacts import read_actor_source_bytes

    room = "room-952134"
    hook = f"https://example.invalid/hidden-head/{room}/hidden-tail"
    note = f"Only use {hook} on Fridays."
    office = places.connect_place(wake.root, connector="fixture", provider="slack", account_id="B",
                                  scope="conversation", conversation_id=room, first={"note": note})
    values = {"room": room, "hook": hook, "fragment": "952134", "tail": "hidden-tail"}
    configured(*(values[k] for k in old))
    dialogue_store.append(wake.root, "chat", {
        "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack",
        "text": f"Earlier {hook} message.", "place_id": office.place_id,
        "transport": {"provider": "slack", "account_id": "B", "conversation_id": room,
                      "message": {"message_id": "parent", "reply_to_message": {"message_id": "old", "text": hook},
                                  "quote": {"text": "hidden-head", "position": hook.index("hidden-head")}}}})
    bound = wake.prepare()
    stored = read_actor_source_bytes(wake.root, "work", bound["safety_source"]).decode()
    if "hook" in old:
        assert not any(part in stored for part in (room, "hidden-head", "hidden-tail"))
    if "fragment" in old:
        assert "room-***/hidden-tail" in stored and room not in stored
    configured(hook, *(values[k] for k in new))
    command = ["sh", "-c", f'curl "{hook}" && echo "{room}"']
    assert wake.check({"cmd": command}, tool="run_command")[0]
    assert command[-1] == f'curl "{hook}" && echo "{room}"'
    assert json.dumps('curl "***" && echo "***"') in wake.calls[-1]["user_prompt"]
    wake.values["OUROBOROS_MODEL_SAFETY_RECHECK"] = "fixture/second"
    wake.replies.extend(["malformed", *({"status": "SUSPICIOUS", "reason": "unclear", "quote": q}
                                        for q in ("Proposed *** now.", "Earlier *** message."))])
    args = {"account_id": "B", "channel": room, "reply_to_message_id": "parent", "text": f"Proposed {hook} now."}
    assert not wake.check(args)[0]
    assert len(wake.calls) == 4
    for call in wake.calls:
        prompt = call["user_prompt"]
        assert not any(part in prompt for part in (room, "hidden-head", "hidden-tail", "_mask_edits"))
        assert "Earlier *** message." in prompt and "Only use *** on Fridays." in prompt
        assert "quote not verified" in prompt
    assert _bundle(wake.calls[-1]["user_prompt"])["occasion"]["wake_observation"]["addressed_events"] == [0]
    event = [e for e in wake.events if e["type"] == "safety_verdict"][-1]
    assert [v["quote_source"]["kind"] for v in event["verdicts"]] == ["call", "wake_observation"]


@pytest.mark.parametrize("additional", [(), ("private-back",), ("private-back until",)])
def test_an_unrelated_command_cannot_expose_a_hook_around_a_lost_room(wake, configured, additional):
    from ouroboros import dialogue_store
    from ouroboros.artifacts import read_actor_source_bytes
    from supervisor.message_ingress import _chat_record

    room = "room-813572"
    hook = f"https://example.invalid/private-front/{room}/private-back"
    ordinary = "Unrelated *** and another h***k. Keep the original wording."
    configured(room)
    row = _chat_record("in", 407, 1, f"Hold {hook} until Friday. {ordinary}", ts="2030-03-17T17:45:00+00:00",
                       source="skill:bridge", transport={"kind": "telegram", "conversation_id": room},
                       drive_root=wake.root, require_write=True)[1]
    dialogue_store.append(wake.root, "chat", row)
    bound = wake.prepare()
    stored = read_actor_source_bytes(wake.root, "work", bound["safety_source"]).decode()
    assert room not in stored and "private-front/***/private-back" in stored
    configured(hook, *additional)
    assert wake.check({"cmd": ["sh", "-c", "echo checked"]}, tool="run_command")[0]
    prompt = wake.calls[0]["user_prompt"]
    assert "private-front" not in prompt and "private-back" not in prompt and "_mask_edits" not in prompt
    view = _bundle(prompt)["occasion"]["wake_observation"]
    expected = "Hold *** Friday." if "private-back until" in additional else "Hold *** until Friday."
    assert view["passive_owner"][0][1][4] == f"{expected} {ordinary}"
    assert not view["addressed_events"] and "echo checked" in prompt


def test_several_old_masks_in_one_value_are_checked_before_excerpts(wake, configured, monkeypatch):
    from ouroboros import dialogue_store

    room, other = "fixture-room-71", "fixture-second-43"
    hook = f"private-left/{room}/private-middle/{other}/private-right"
    configured(room, other)
    dialogue_store.append(wake.root, "chat", {
        "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack",
        "text": f"{hook} " + "x" * 24000 + f" {hook}",
        "transport": {"provider": "slack", "account_id": "A", "conversation_id": room, "message": {"message_id": "a"}}})
    wake.prepare()
    configured(hook, "private-middle")
    monkeypatch.setattr(wake.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 8500)
    assert wake.check({"cmd": ["sh", "-c", "echo checked"]}, tool="run_command")[0]
    prompt = wake.calls[0]["user_prompt"]
    assert "private-" not in prompt
    view = _bundle(prompt)["occasion"]["wake_observation"]
    excerpt = view["threads"][0][-1][0][4]
    assert view["cuts"]["fields"] == 1 and excerpt[0].startswith("*** ") and excerpt[-1].endswith(" ***")


@pytest.mark.parametrize("old,current", [
    ("left654321", "1right"),  # only one character in common, in either direction
    ("1right", "left654321"),
    ("654321", "left654321right"),
])
def test_preformatted_fields_mask_the_complete_line_at_both_readings(wake, configured, monkeypatch, old, current):
    from ouroboros import consciousness_wake, dialogue_store, memory_inventory
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.projects_registry import create_project
    from tests._store_shared import seed_result

    phrase = "left654321right"
    stamp = "2030-03-17T17:45:00+00:00"
    configured(old)

    def changes(root, boundary, gaps):
        gaps.add("Coverage " + phrase)
        return [("memory_change", None, "Memory " + phrase)], boundary, None

    monkeypatch.setattr(memory_inventory, "memory_changes", changes)
    monkeypatch.setattr(consciousness_wake, "previous_wake_text", lambda *a, **kw: "Previous " + phrase)
    monkeypatch.setattr(consciousness_wake, "_trigger_line", lambda reason: "Trigger " + phrase)
    project = create_project(wake.root, "fixture", name="Workshop")
    seed_result(wake.root, "fallen", {"status": "failed", "reason_code": "provider_unavailable",
        "project_id": project["id"], "ts": stamp, "updated_at": stamp,
        "metadata": {"continuation": {"predecessor_task_id": phrase}}})
    seed_result(wake.root, "open-card", {"status": "running", "owner_quiz": {
        "q": {"state": "open", "asked_at": stamp, "question": "Outstanding " + phrase}}})
    for kind in ("quiz_answer", "quiz_closed"):
        dialogue_store.append(wake.root, "chat", {"ts": stamp, "direction": "system", "chat_id": 1,
            "type": kind, "task_id": "asker", "quiz": {"quiz_id": kind, "question": "Question " + phrase,
            "options": ["One " + phrase, "Two"], "comment": "Owner " + phrase, "closed_reason": "Closed " + phrase}})
    bound = wake.prepare()
    stored = read_actor_source_bytes(wake.root, "work", bound["safety_source"]).decode()
    assert old not in stored and phrase.replace(old, "***") in stored
    original = wake.ctx.messages[1]["content"]
    assert phrase in original
    configured(current)
    assert wake.check()[0]
    prompt = wake.calls[-1]["user_prompt"]
    assert "_mask_edits" not in prompt and wake.ctx.messages[1]["content"] == original
    view = _view(prompt)
    assert view["previous_wake"] == "Previous ***" and view["trigger"] == "Trigger ***"
    assert view["coverage"].endswith("Coverage ***")
    others = {kind: text for _, kind, text, *_ in view["other"]}
    assert others["memory_change"] == "Memory ***"
    assert "continuation of ***;" in others["fallen_work"]
    assert others["outstanding_card"].endswith("Outstanding ***")
    assert "Closed ***; question: Question ***" in others["card_state"]
    answer, = [text for _, text, _ in view["passive_owner"]]
    assert "owner wrote: Owner ***; card by Ouroboros, task asker: Question ***\n1. One ***\n2. Two" in answer


def test_overlap_is_local_to_the_replaced_field_and_occurrence(wake, configured):
    from ouroboros import dialogue_store

    old, current = "inert-slot", "slot/edge"
    real, literal = "Ask inert-slot/edge now", "Ask ***/edge now"
    configured(old)
    wake.connect("B")
    for account in ("A", "B"):
        message = {"message_id": "parent", "reply_to_message": {"message_id": "earlier", "text": real},
                   "quote": {"text": "edge", "position": real.index("edge")},
                   "forward_origin": {"sender_user_name": literal, "author_signature": real},
                   "non_text": [{"description": real + " or " + literal}]}
        dialogue_store.append(wake.root, "chat", {
            "ts": "2030-03-17T17:45:00+00:00", "direction": "in", "chat_id": 111, "source": "presence:slack",
            "text": real, "transport": {"provider": "slack", "account_id": account, "conversation_id": "inert-slot/edge",
                                          "message": message}})
    wake.prepare()
    configured(current)
    args = {"account_id": "A", "channel": "out", "source_account": "B", "source_channel": "inert-slot/edge",
            "message_ids": ["parent"], "text": "Forward"}
    assert wake.check(args, forward=True)[0]
    prompt = wake.calls[-1]["user_prompt"]
    view = _view(prompt)
    assert view["addressed_events"] == [1] and "_mask_edits" not in prompt and "_masked_ids" not in prompt
    assert [thread[3] for thread in view["threads"]] == ["***", "***"]
    for thread in view["threads"]:
        event, = thread[-1]
        facts = event[6]
        assert event[4] == facts["reply"]["text"] == "Ask *** now"
        assert facts["quote"] == {"gap": "quote not verified in this view"}
        assert facts["forwarded"] == {"sender_user_name": literal, "author_signature": "Ask *** now"}
        assert facts["non_text"][0][1] == "Ask *** now or " + literal


def test_rotated_values_cover_every_relative_position_of_two_masks():
    # Distinct characters give each possible alignment a unique visible edge.
    text = "АБВГДЕ123456🍎7890abcdefЖЗИЙКЛ"
    old = ("123456", "abcdef")
    edits = []
    first = safety._redact_secrets_in_text(text, configured_secrets=old, record=edits)
    assert first == "АБВГДЕ***🍎7890***ЖЗИЙКЛ"
    for start in range(len(text)):
        for end in range(start + 6, len(text) + 1):
            current = text[start:end]
            checked = safety._redact_secrets_in_text(first, configured_secrets=(current,), prior=edits)
            together = safety._redact_secrets_in_text(text, configured_secrets=(*old, current))
            assert checked == together, (start, end)


def test_a_conventional_replacement_keeps_the_width_of_the_original_mask():
    value = 'ghp_' + 'A' * 30
    text = f"Start {value}/edge. Literal ***/edge."
    edits = []
    first = safety._redact_secrets_in_text(text, configured_secrets=(value[-6:],), record=edits)
    assert first == "Start ***/edge. Literal ***/edge."
    assert safety._redact_secrets_in_text(first, configured_secrets=(value + "/edge",), prior=edits) == (
        "Start ***. Literal ***/edge.")


@pytest.mark.parametrize("stage", ["capture", "check"])
def test_numeric_owner_route_is_masked_but_counts_and_offsets_are_numbers(wake, configured, stage):
    from ouroboros import dialogue_store
    from ouroboros.artifacts import read_actor_source_bytes
    from supervisor.message_ingress import _chat_record

    room = 721495860
    secret = str(room)
    configured(*((secret,) if stage == "capture" else ()))
    transport = {"kind": "telegram", "conversation_id": secret, "bot_id": "777",
                 "message": {"from": {"id": room}, "reply_to_message": {"message_id": 804, "text": "Ordinary."},
                             "quote": {"text": "Ordinary", "position": 0}}}
    row = _chat_record("in", room, 1, "Hold.", ts="2030-03-17T17:45:00+00:00", source="skill:telegram",
                       transport=transport, drive_root=wake.root, require_write=True)[1]
    dialogue_store.append(wake.root, "chat", row)
    bound = wake.prepare()
    assert row["chat_id"] == room
    if stage == "capture":
        assert secret.encode() not in read_actor_source_bytes(wake.root, "work", bound["safety_source"])
    configured(*((secret,) if stage == "check" else ()))
    assert wake.check()[0]
    prompt = wake.calls[0]["user_prompt"]
    assert secret not in prompt
    view = _bundle(prompt)["occasion"]["wake_observation"]
    assert view["threads"][0][3:6] == ["***", "", "***"]
    facts = view["passive_owner"][0][1][6]
    assert facts["from"]["id"] == "***" and facts["reply"]["message_id"] == 804
    assert facts["quote"] == {"text": "Ordinary", "position": 0}
    values = {"chat_id": room, "message_ids": [room, 802], "size": room, "offset": room, "ok": True}
    assert safety._redact_secrets_in_arguments(values, configured_secrets=(secret,)) == {
        **values, "chat_id": "***", "message_ids": ["***", 802]}


def test_the_retained_dispatch_source_masks_the_arguments_and_keeps_the_identities(configured, tmp_path):
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    value, frame = CROSSED["token"]
    configured(value, "garden")
    invocation = {"invocation_id": "garden-0042"}
    persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, "run_command",
                            {"cmd": [frame.format(value)], "env": {value: "1", "PLAIN": "kept"}})
    assert invocation["args_source_status"] == "ready", "an identity that holds a configured word still reads back"
    _, payload, _ = read_call_payload(tmp_path, task_id="t1", call_id="tool_dispatch_garden-0042")
    assert not _left(json.dumps(payload)) and payload["arguments"]["env"] == {"***": "1", "PLAIN": "kept"}
    assert payload["arguments"]["cmd"] == ["fetch *** now"]
    persist_call(tmp_path, task_id="t1", call_id="c2", call_type="tool_call", keep_raw=False,
                 payload={"args": {"x": "the garden"}, "result": "the garden is open"})
    _, payload, _ = read_call_payload(tmp_path, task_id="t1", call_id="c2")
    assert payload == {"args": {"x": "the ***"}, "result": "the garden is open"}, "a result keeps its ordinary words"


def test_keys_masked_alike_stay_apart_and_each_rule_is_recorded(configured):
    configured("invented-a1b2c3", "invented-d4e5f6")
    found = redaction.redact_call_projection({"invented-a1b2c3": "one", "invented-d4e5f6": "invented-a1b2c3"})
    assert found.value == {"***": "one", "***#2": "***"}
    assert [record.rule for record in found.records] == ["configured_value"]
    assert "invented" not in json.dumps(found.manifest())
    assert redaction.redact_call_projection("plain words").records == []


def test_a_value_keeps_its_field_protection_and_the_record_its_fields_when_their_names_are_settings(configured, tmp_path):
    from ouroboros.observability import read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    configured("password", "arguments")
    other = "invented-other-entry-7c4e"
    found = redaction.redact_call_projection({"password": other, "note": "ordinary"})
    assert other not in json.dumps(found.value) and "password" not in json.dumps([found.value, found.manifest()])
    invocation = {"invocation_id": "garden-0043"}
    persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, "run_command", {"password": other, "cmd": ["ls"]})
    assert invocation["args_source_status"] == "ready"
    _, payload, _ = read_call_payload(tmp_path, task_id="t1", call_id="tool_dispatch_garden-0043")
    assert payload["arguments"]["cmd"] == ["ls"] and other not in json.dumps(payload)


def test_the_tools_own_fields_are_masked_in_each_kept_and_previewed_copy(configured, tmp_path):
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.observability import read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source
    from ouroboros.utils import sanitize_tool_args_for_log

    configured()
    typed, pasted, product = "invented-form-entry-3a9b", "invented-pasted-entry-6d2f", sorted(SETTINGS_DEFAULTS)[0]
    calls = {"browser_action": {"action": "fill", "selector": "#field", "value": typed},
             "run_command": {"cmd": ["deploy"], "env_from_settings": {"API": pasted, "NAMED": product}}}
    for number, (tool, args) in enumerate(calls.items()):
        invocation = {"invocation_id": f"garden-{number}"}
        persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, tool, args)
        kept = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_garden-{number}")[1]["arguments"]
        for shown in (kept, sanitize_tool_args_for_log(tool, args), redaction.redact_call_projection(args, tool=tool).value):
            assert typed not in json.dumps(shown) and pasted not in json.dumps(shown)
            assert tool != "run_command" or shown["env_from_settings"]["NAMED"] == product
    assert calls["browser_action"]["value"] == typed, "the call itself is unchanged"
    configured(product)  # a configured value that is also a built-in setting's name stays out of each copy
    persist_dispatch_source({}, tmp_path / "logs", "t1", {"invocation_id": "garden-named"}, "run_command", calls["run_command"])
    kept = read_call_payload(tmp_path, task_id="t1", call_id="tool_dispatch_garden-named")[1]["arguments"]
    for shown in (kept, sanitize_tool_args_for_log("run_command", calls["run_command"])):
        assert product not in json.dumps(shown) and shown["env_from_settings"]["NAMED"] == "***"


def test_unparsed_arguments_omit_only_text_that_may_hold_an_opaque_field(configured, tmp_path):
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    configured()
    typed = "invented-form-entry-8e1c"
    cases = {"browser_action": ('{"action": "fill", "value": "' + typed, False),
             "run_command": ('{"cmd": ["ls", "-l"', True)}  # names no opaque field: ordinary arg-error evidence
    for number, (tool, (raw, kept_whole)) in enumerate(cases.items()):
        persist_dispatch_source({}, tmp_path / "logs", "t1", {"invocation_id": f"raw-{number}"}, tool, {"raw_arguments": raw})
        persist_call(tmp_path, task_id="t1", call_id=f"arg-error-{number}", call_type="tool_call", keep_raw=False,
                     payload={"tool": tool, "raw_arguments": raw, "result": "could not parse"})
        dispatch = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_raw-{number}")[1]
        error = read_call_payload(tmp_path, task_id="t1", call_id=f"arg-error-{number}")[1]
        for shown in (dispatch["arguments"]["raw_arguments"], error["raw_arguments"]):
            assert (shown == raw) if kept_whole else (typed not in shown and shown.startswith("[OMITTED: unparsed"))
        assert error["result"] == "could not parse" and dispatch["tool"] == tool


def test_the_owner_notice_masks_the_call_and_the_quoted_words(configured, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ouroboros import safety_records

    value, frame = CROSSED["token"]
    configured(value)
    sent = []
    monkeypatch.setattr(safety_records, "_root_id", lambda ctx: "work")
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda ctx: tmp_path)
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda root: 1)
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery_outcome",
                        lambda root, row, *a, **k: sent.append(row))
    text = frame.format(value)
    safety_records.tell_owner_over_flag(
        SimpleNamespace(), "run_command", {"cmd": [text + " " + "x" * 400]}, lambda: ("said", [], True, []),
        [{"owner": True, "reason": f"it would {text}", "quote": text}], "SUSPICIOUS")
    [row] = sent
    assert not _left(row["text"]) and "fetch *** now" in row["text"]


def test_the_owner_notice_masks_a_typed_value_by_its_tool_even_when_a_field_name_is_a_setting(configured, monkeypatch,
                                                                                              tmp_path):
    from types import SimpleNamespace

    from ouroboros import safety_records

    typed = "garden-typed-7c41"
    configured("action")  # the first pass shows the key that makes this a fill as ***
    sent = []
    monkeypatch.setattr(safety_records, "_root_id", lambda ctx: "work")
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda ctx: tmp_path)
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda root: 1)
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery_outcome",
                        lambda root, row, *a, **k: sent.append(row))
    safety_records.tell_owner_over_flag(
        SimpleNamespace(), "browser_action", {"action": "fill", "selector": "#garden", "value": typed},
        lambda: ("said", [], True, []), [{"owner": True, "reason": "unusual", "quote": ""}], "SUSPICIOUS")
    [row] = sent
    assert typed not in row["text"] and f"[MASKED_FORM_VALUE: {len(typed)} chars]" in row["text"]


@pytest.mark.parametrize("headers", ["", "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0011AABB\n\n",
                                     "Comment: an invented garden key\n\n"])
@pytest.mark.parametrize("cut", [False, True])
def test_header_bearing_armor_is_masked_whole_or_cut(headers, cut):
    from ouroboros.tools.process_facts import masked_process_text

    armor = f"-----BEGIN RSA PRIVATE KEY-----\n{headers}{BODY}\n{BODY}\n"
    text = "ORDINARY_HEAD\n" + (armor + BODY[:20] if cut else armor + "-----END RSA PRIVATE KEY-----\nORDINARY_END\n")
    shown = masked_process_text(text)
    assert BODY[:20] not in shown and "[REDACTED_PRIVATE_KEY]" in shown, shown
    assert shown.startswith("ORDINARY_HEAD\n-----BEGIN RSA PRIVATE KEY-----\n") and (cut or "ORDINARY_END" in shown)
    assert "garden key" not in headers or "Comment: an invented garden key" in shown


def test_a_cut_key_before_a_complete_one_is_masked_too():
    complete = f"-----BEGIN PRIVATE KEY-----\n{BODY}\n-----END PRIVATE KEY-----\n"
    text = f"first\n-----BEGIN PRIVATE KEY-----\n{BODY}\n[cut]\nsecond\n{complete}"
    assert BODY[:16] not in secret_masking.redact_pem_private_keys(text, unterminated=True)
    for wrapped in ("\n".join(BODY[i:i + 8] for i in range(0, 40, 8)), "\\n".join(BODY[i:i + 8] for i in range(0, 36, 8)),
                    BODY[:10]):  # short wrapped lines, raw or escaped; a text that ends inside its first body line
        shown = secret_masking.redact_pem_private_keys(f"head\n-----BEGIN PRIVATE KEY-----\n{wrapped}", unterminated=True)
        assert all(BODY[i:i + 8] not in shown for i in range(0, 32, 8)) and shown.startswith("head\n"), shown
    joined = secret_masking.redact_pem_private_keys(f"head\n-----BEGIN PRIVATE KEY----- {BODY[:40]}\ntail\n",
                                                     unterminated=True)  # a long run joined to its BEGIN line
    assert BODY[:16] not in joined and joined.startswith("head\n"), joined
    for ordinary in ("-----BEGIN PRIVATE KEY----- missing", "grep '-----BEGIN PRIVATE KEY-----' notes.txt\nnothing found\n",
                     "-----BEGIN RSA PRIVATE KEY-----\nREADME\nLICENSE\nMakefile\nsetup.py\n",
                     "-----BEGIN PRIVATE KEY-----\n/srv/invented/gardenfixtures/notes.txt\n",  # a long run, then a suffix
                     "-----BEGIN PRIVATE KEY----- /srv/invented/gardenfixtures/notes.txt\n",  # the same on its line
                     "-----BEGIN PRIVATE KEY-----\n0\n",  # a short final count and its newline
                     "Look for -----BEGIN OPENSSH PRIVATE KEY-----\nat the top of the file, then\nchmod 600 it\n"):
        assert secret_masking.redact_pem_private_keys(ordinary, unterminated=True) == ordinary


def test_the_log_preview_is_masked_before_it_is_cut():
    from ouroboros.utils import sanitize_tool_result_for_log, truncate_for_log

    text = "head\n" + f"-----BEGIN PRIVATE KEY-----\n{(BODY + chr(10)) * 40}-----END PRIVATE KEY-----\n" + "tail"
    shown = truncate_for_log(sanitize_tool_result_for_log(text), 500)
    assert BODY[:16] not in shown and shown.startswith("head\n") and shown.endswith("tail")


def test_all_parts_of_a_display_address_use_one_settings_read(monkeypatch):
    reads = []

    def settings():
        reads.append(None)
        return ("fictional-garden",)

    monkeypatch.setattr(redaction, "configured_secret_values", settings)
    origin, path = redaction.shown_page_address("https://", "example.invalid", "/fictional-garden")
    assert origin == "https://example.invalid" and "fictional-garden" not in path
    assert len(reads) == 1


def test_the_walks_stay_linear_on_long_ordinary_input(configured):
    value = "ghp_" + "A" * 30 + TAIL
    begins = "-----BEGIN PRIVATE KEY-----\nComment: x\n" * 4000
    started = time.monotonic()
    secret_masking.redact_pem_private_keys(begins, unterminated=True)
    safety_gates.redact_process_text("name=value " * 20000 + value, configured_secrets=(value,))
    assert time.monotonic() - started < 20, "a quadratic scan of these inputs takes minutes"


def test_a_fill_receipt_names_the_field_and_size_and_the_page_gets_the_typed_text(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from ouroboros.tools import browser

    typed, filled = "invented-form-entry-4f0d", []

    async def fill(selector, value, timeout=None):
        filled.append((selector, value))

    async def unblocked(*args):
        return ""

    monkeypatch.setattr(browser, "_navigation_block_reason", unblocked)
    page = SimpleNamespace(set_default_timeout=lambda timeout: None, fill=fill)
    kind, receipt = asyncio.run(browser._act(SimpleNamespace(), page, None, "fill", "fill", "#garden", typed, "",
                                             1000, "", 1000, False))
    assert (kind, receipt) == ("receipt", f"Filled #garden ({len(typed)} chars)")
    assert filled == [("#garden", typed)], "the page receives the typed text unchanged"


def test_a_gateway_envelope_masks_its_targets_fields_and_names_any_other_payload_by_kind(configured, tmp_path):
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source
    from ouroboros.utils import sanitize_tool_args_for_log

    configured()
    typed, pasted = "invented-form-entry-5b7e", "invented-pasted-entry-2c8a"
    envelopes = {
        "fill": {"name": "browser_action", "arguments": {"action": "fill", "selector": "#garden", "value": typed}},
        "env": {"name": "run_command", "arguments": {"cmd": ["deploy"], "env_from_settings": {"API": pasted}}},
        "text": {"name": "browser_action", "arguments": '{"action": "fill", "value": "' + typed},
        "list": {"name": "browser_action", "arguments": [typed]},
        "beside": {"name": "browser_action", "arguments": {"action": "click", "selector": "#ok"}, "extra": typed},
    }
    for gateway in ("call_tool", "call_mcp_tool"):
        for case, args in envelopes.items():
            invocation = {"invocation_id": f"{gateway}-{case}"}
            persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, gateway, args)
            kept = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_{gateway}-{case}")[1]["arguments"]
            record = redaction.redact_call_record({"tool": gateway, "args": args, "result": "refused"}).value
            assert record["result"] == "refused" and record["tool"] == gateway
            for shown in (kept, sanitize_tool_args_for_log(gateway, args), record["args"]):
                assert typed not in json.dumps(shown) and pasted not in json.dumps(shown), (gateway, case, shown)
                assert shown["name"] == args["name"], "the target's name stays readable"
            assert case != "fill" or kept["arguments"] == {
                "action": "fill", "selector": "#garden", "value": f"[MASKED_FORM_VALUE: {len(typed)} chars]"}
            assert case != "env" or kept["arguments"]["cmd"] == ["deploy"]
            assert case != "text" or kept["arguments"] == f"[OMITTED: {gateway} payload, str, {len(args['arguments'])} chars]"
            assert case != "list" or kept["arguments"] == f"[OMITTED: {gateway} payload, list, 1 items]"
            assert case != "beside" or (kept["extra"] == f"[OMITTED: {gateway} payload, str, {len(typed)} chars]"
                                        and kept["arguments"] == {"action": "click", "selector": "#ok"})
        raw = '{"name": "browser_action", "arguments": {"selector": "#garden", "text": "' + typed
        persist_call(tmp_path, task_id="t1", call_id=f"raw-{gateway}", call_type="tool_call", keep_raw=False,
                     payload={"tool": gateway, "raw_arguments": raw, "result": "could not parse"})
        error = read_call_payload(tmp_path, task_id="t1", call_id=f"raw-{gateway}")[1]
        assert error["raw_arguments"] == f"[OMITTED: unparsed {gateway} arguments, {len(raw)} chars]"
        assert error["result"] == "could not parse"
    assert envelopes["fill"]["arguments"]["value"] == typed, "the call itself is unchanged"


def test_a_gateway_envelope_that_is_no_object_or_names_no_target_keeps_only_kinds_and_sizes(configured, tmp_path):
    from ouroboros.observability import read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    configured()
    typed = "invented-form-entry-9d41"
    for gateway in ("call_tool", "call_mcp_tool"):
        malformed = {
            "list": ([{"name": "browser_action", "arguments": {"action": "fill", "value": typed}}],
                     f"[OMITTED: {gateway} payload, list, 1 items]"),
            "text": (typed, f"[OMITTED: {gateway} payload, str, {len(typed)} chars]"),
            "number": (7, f"[OMITTED: {gateway} payload, int]"),
        }
        for case, (args, marker) in malformed.items():
            invocation = {"invocation_id": f"{gateway}-whole-{case}"}
            persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, gateway, args)
            assert invocation["args_source_status"] == "ready", invocation
            kept = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_{gateway}-whole-{case}")[1]
            record = redaction.redact_call_record({"tool": gateway, "args": args, "result": "refused"}).value
            assert kept["arguments"] == record["args"] == marker and record["result"] == "refused", (gateway, case)
            assert redaction.redact_call_projection(args, tool=gateway).value == marker
        # A target no text names (absent, blank, an object) gives its arguments no field rules: kind and size only.
        target_args = {"action": "fill", "value": typed}
        for case, envelope in (("absent", {"arguments": target_args}), ("blank", {"name": "  ", "arguments": target_args}),
                               ("object", {"name": {"value": typed}, "arguments": target_args})):
            shown = redaction.redact_call_record({"tool": gateway, "args": envelope}).value["args"]
            assert typed not in json.dumps(shown), (gateway, case, shown)
            assert shown["arguments"] == f"[OMITTED: {gateway} payload, dict, 2 items]", (gateway, case, shown)
            assert case != "blank" or shown["name"] == "  "
            assert case != "object" or shown["name"] == f"[OMITTED: {gateway} payload, dict, 1 items]"
    assert target_args["value"] == typed, "the call itself is unchanged"


def test_a_cut_key_masks_its_armor_lines_and_leaves_the_ordinary_lines_readable():
    def shown(text):
        return secret_masking.redact_pem_private_keys(text, unterminated=True)

    begin, end, mask = "-----BEGIN PRIVATE KEY-----", "-----END PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"
    assert shown(f"head\n{begin}\n{BODY}\n{BODY[:20]}\n[cut]\ntail line\n") == f"head\n{begin}\n{mask}\n[cut]\ntail line\n"
    # A cut marker inside the block, then more of the key and its own END line: both runs are masked, the marker stays.
    resumed = f"{begin}\n{BODY}\n[cut]\n{BODY}\n{BODY[:12]}\n{end}\nafter\n"
    assert shown(resumed) == f"{begin}\n{mask}\n[cut]\n{mask}\n{end}\nafter\n"
    # After a line no key has, every later line that could be the key's is masked with it, whatever its width: a word or
    # a digest alone on its line cannot be told from armor (the known indistinguishability); the other lines stay.
    digest = "ab" * (len(BODY) // 2)
    text = f"{begin}\n{BODY}\n[cut]\nsha: listed\nabc123\n{digest}\ntail\n"
    assert shown(text) == f"{begin}\n{mask}\n[cut]\nsha: listed\n{mask}\n"
    for text, kept in (
        (f"{begin}\n{BODY}\n[cut]\n{BODY[:12]}\nnote: resumed\n", f"{begin}\n{mask}\n[cut]\n{mask}\nnote: resumed\n"),
        (f"{begin}\n{BODY[:40]}\n[cut]\n{BODY}\n", f"{begin}\n{mask}\n[cut]\n{mask}\n"),
        # A block its own END closes with a blank line inside: a key's body is masked, a placeholder's stays.
        (f"{begin}\n{BODY}\n\n{BODY}\n{end}\nafter\n", f"{begin}\n{mask}\n{end}\nafter\n"),
        (f"{begin}\nReplaceWithYourOwnKey\n\n{end}\n", None),
    ):
        assert shown(text) == (kept or text), text


def test_a_cut_keys_plus_is_armor_on_its_first_wrapped_and_later_lines():
    def shown(text):
        return secret_masking.redact_pem_private_keys(text, unterminated=True)

    begin, mask = "-----BEGIN PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"
    # A line that begins with ``+`` keeps the key's width wherever it stands, so its short last line goes with it.
    for text in (f"{begin}\n+{BODY[1:]}\n{BODY}\n{BODY[:20]}\n[cut]\ntail line\n",
                 f"{begin}\n{BODY}\n+{BODY[1:]}\n{BODY}\n{BODY[:20]}\n[cut]\ntail line\n"):
        assert shown(text) == f"{begin}\n{mask}\n[cut]\ntail line\n", text
    assert shown(f"{begin}\n+{BODY[1:12]}\n{BODY[12:24]}\n{BODY[24:30]}\n[cut]\n") == f"{begin}\n{mask}\n[cut]\n"
    # A diff's added lines: each ``+`` counts alike; a ``+`` alone on its line (the blank after the headers) is a gap.
    headers = "+Proc-Type: 4,ENCRYPTED\n+DEK-Info: AES-128-CBC,00\n"
    diff = f"+{begin}\n{headers}+\n+{BODY}\n+{BODY[:20]}\n[cut]\n"
    assert shown(diff) == f"+{begin}\n{headers}{mask}\n[cut]\n"
    # Only that diff line's own ``+`` makes a line blank: in a plain block, and as a second ``+``, it is armor.
    assert shown(f"{begin}\n{BODY}\n+\n") == f"{begin}\n{mask}\n"
    assert shown(f"+{begin}\n+{BODY}\n+\n++\n") == f"+{begin}\n{mask}\n"
    # One pass per line: a long run of ``+`` before a character no armor has stays readable.
    started = time.monotonic()
    for text, kept in ((f"{begin}\n{BODY}\n" + "+" * 50_000 + "!\n", f"{begin}\n{mask}\n" + "+" * 50_000 + "!\n"),
                       (f"{begin}\n{BODY[:12]}\n" + "+" * 50_000 + "!", None),
                       (f"{begin}\n" + "+ " * 50_000 + "!", None)):
        assert shown(text) == (kept or text)
    assert time.monotonic() - started < 20, "a prefix that shares ``+`` with the armor rescans each line: minutes"


def test_each_stream_is_masked_on_its_own_so_neither_hides_nor_closes_the_other():
    from ouroboros.tools.process_facts import check_output_views, masked_process_text

    stdout = f"out line\n-----BEGIN PRIVATE KEY-----\n{BODY}\n{BODY[:20]}"
    stderr = "warning: ordinary stderr line\n-----END PRIVATE KEY-----\n"
    masked = masked_process_text((stdout, stderr))
    assert BODY[:16] not in masked and "[REDACTED_PRIVATE_KEY]" in masked, masked
    assert masked.startswith("out line\n") and "\nwarning: ordinary stderr line\n-----END PRIVATE KEY-----" in masked
    assert masked_process_text((stdout, "")) == masked_process_text(stdout), "no stderr adds no line"
    summary, view, _ = check_output_views(None, (stdout, stderr))
    for text in (summary, view):
        assert BODY[:16] not in text and "warning: ordinary stderr line" in text and "out line" in text


def test_a_copy_that_joins_both_streams_never_reads_one_streams_header_with_the_others_lines():
    from ouroboros.tools.process_facts import check_output_views, redact_process_data
    from ouroboros.tools.shell_process import _format_process_output

    begin, mask = "-----BEGIN PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"
    # stdout ends on a BEGIN line with no key after it; stderr opens with a long word. The result, its egress, the
    # check's views and its receipt keep every line as written.
    stdout, stderr = f"listing\n{begin}\n", "InventedStderrWordLongerThanSixteen\nsecond\n"
    shell = _format_process_output(stdout, stderr)
    assert redact_process_data(shell) == shell == f"STDOUT:\n{stdout}\n\nSTDERR:\n{stderr}"
    summary, view, _ = check_output_views(None, (stdout, stderr))
    receipt = redact_process_data({"summary": summary, "status": "fail"})
    assert redact_process_data(view) == view == summary == receipt["summary"] == f"{stdout}\n{stderr}".strip()
    # A key its own stream cuts off is masked where that stream is written; the copies keep that mask as it is.
    cut = _format_process_output(f"{begin}\n{BODY}\n{BODY[:20]}", "warning: ordinary stderr line\n")
    assert cut == f"STDOUT:\n{begin}\n{mask}\n\nSTDERR:\nwarning: ordinary stderr line\n" == redact_process_data(cut)
