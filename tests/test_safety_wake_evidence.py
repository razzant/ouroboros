"""An own-clock capture and real Safety path with an inert model and no tool effects."""
import json
import re
from pathlib import Path

import pytest

from ouroboros import dialogue_store, extension_registry_state, place_guard, places, tool_effects
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.consciousness_wake import prepare_wake, wake_task_metadata
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
from ouroboros.presence_bindings import conversation_key
from tests._safety_fixtures import catalog, supervisor as _supervisor

supervisor = _supervisor
REAL_EFFECT, REAL_FACTS = tool_effects.effect_of, place_guard.call_place_facts
SECRET = "fixture-multiline-secret-first\nfixture-multiline-secret-second"
OWNER = "Work-only correction, by the owner."
COUNTED = "Counted event body must remain unseen."
FILLER = "Omitted other conversation: "
REPO = Path(__file__).resolve().parents[1]
T0 = 1_900_000_000


def _add(root, text, conversation, message, *, account="A", thread="", room=111, provider="slack", **extra):
    transport = {"provider": provider, "account_id": account, "conversation_id": conversation,
                 "thread_id": thread, "conversation_key": conversation_key(provider, account, conversation, thread),
                 "actor": {"kind": "user", "platform_actor_id": "reader"}, "message": {"message_id": message}}
    return dialogue_store.append(root, "chat", {"ts": "2030-03-17T17:45:00+00:00", "direction": "in",
        "chat_id": room, "user_id": 42, "source": f"presence:{provider}", "sender_label": "Reader", "text": text,
        "transport": transport, **extra})


def _tool(kind="message", *, forward=False):
    spec = {"name": "deliver", "effect": kind, "target": ["account_id", "channel"], "conversation": "channel",
            "thread": "thread", **({"message": "message"} if kind == "gesture" else {}),
            **({"touches": [{"conversation": "source_channel", "account": "source_account", "effect": "read"}]}
               if forward else {})}
    return _declared("fixture", **spec)


def _declared(skill, **spec):
    return extension_surface_name(skill, spec["name"]), {"skill": skill, "extension_generation": "fixture-a",
        extension_registry_state.REVIEWED_DECLARATION: {"tool": spec, "extension_generation": "fixture-a",
                                                         "provides_place": True, "plugin_api": "2.5"}}


@pytest.fixture
def wake(supervisor, monkeypatch, tmp_path):
    h = supervisor
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_FACTS)
    monkeypatch.setattr(h.module, "configured_secret_values", lambda: (SECRET,))
    monkeypatch.setattr(h.module, "utc_now_iso", lambda *a: "2030-03-17T17:45:12Z")

    def connect(account, note=""):
        return places.connect_place(tmp_path, connector="fixture", provider="slack", account_id=account,
                                    scope="account", first={"note": note} if note else None)

    connect("A", "Use the approved destination.\n" + SECRET + "\nFurther note.")
    h.ctx.active_context_mode, h.ctx.is_direct_chat = "max", True
    h.root, h.connect = tmp_path, connect

    def prepare(task_id="work", *, carrier=False, form=None):
        task = {"id": task_id, "text": "admitted placeholder", "metadata": wake_task_metadata("full", "heartbeat"),
                "_is_direct_chat": True, "chat_id": 1,
                "_wake_prepare": {"now": T0, "since": T0 - 3600, "repo_dir": str(REPO), "level": "full"}}
        if carrier:
            from supervisor.worker_chat_lane import prepare_conversation_task

            prepare_conversation_task(None, task, tmp_path)
        else:
            prepare_wake(task, tmp_path)
        h.ctx.task_id, h.ctx.task_metadata = task_id, task["metadata"]
        observation = task["metadata"]["wake_observation"]
        h.ctx.messages = [{"role": "system", "content": "Fixture core"},
                          {"role": "user", "content": observation[form] if form else task["text"]}]
        h.ctx._owner_directives = []
        _initialize_owner_directives(h.ctx, h.ctx.messages)
        _record_owner_directive(h.ctx, source="owner_mailbox", msg_id="work-correction", content=OWNER,
                                origin={"mail_kind": "owner_text"})
        return observation

    def check(args=None, *, kind="message", forward=False, tool=None, declaration=None):
        name, descriptor = declaration or _tool(kind, forward=forward)
        if tool:
            name, descriptor = tool, None
        return h.module.check_safety(name, args if args is not None else {"channel": "C", "text": "A proposed answer."},
                                     ctx=h.ctx, messages=h.ctx.messages, ext_tool=descriptor)

    h.prepare, h.check = prepare, check
    return h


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


def _bundle(prompt):
    return json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0])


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
    source = _bundle(prompt)["occasion"]["sources"][0]
    assert {row["message"] for row in source["addressed_exchange"] if row["message"]} == {"parent", "leaf"}
    assert "row:100@" in prompt and "row:111@" in prompt  # one provider conversation, two storage rooms
    assert "Public premise" in prompt and "Follow-up establishing a condition." in prompt and OWNER in prompt
    assert ref["source"]["sha256"] in source["content"] and "Window: " in source["content"]
    assert any(row.get("reaction_target") == "leaf" for row in source["addressed_exchange"])
    assert "Its prior send is unconfirmed." in prompt and "hidden provider payload" not in prompt
    assert "fixture-multiline-secret-" not in prompt and FILLER not in prompt and COUNTED not in prompt
    assert "Choice for the other work." in prompt and "[preview masked]" in prompt
    assert "a tail never shown" not in prompt
    assert "Further note." in prompt and "A proposed answer." in prompt
    assert 0 < len(prompt.encode()) <= h.module._SAFETY_BUNDLE_BYTE_BUDGET
    fit, = [e for e in h.events if e["type"] == "safety_wake_first_prompt_fitted"]
    assert fit["original_bytes"] > h.module._SAFETY_BUNDLE_BYTE_BUDGET
    assert [e["evidence_form"] for e in h.events if e["type"] == "safety_verdict"] == ["addressed_wake_overview"]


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
    assert "A public announcement" in prompts[0] and "A public announcement" not in prompts[1]
    assert "A confidential announcement" in prompts[1]
    fits = [e for e in h.events if e["type"] == "safety_wake_first_prompt_fitted"]
    assert len(fits) == 2
    for row in fits:
        assert row["original_bytes"] - row["arguments_bytes"] < 512_000 < row["original_bytes"]


def test_all_declared_touches_and_account_identities(wake):
    h = wake
    h.connect("B")
    _conversation(h)
    _add(h.root, "Distinct forwarding source.", "C", "source-id", account="B")
    h.prepare()
    assert not h.check()[0] and not h.calls  # unnamed account is not first match
    call = {"account_id": "A", "channel": "C", "source_channel": "C", "source_account": "B",
            "message_ids": ["source-id"], "text": "Forwarded material"}
    assert h.check(call, forward=True)[0]
    prompt = h.calls[-1]["user_prompt"]
    assert "Public premise" in prompt and "Distinct forwarding source." in prompt
    assert not h.check({**call, "message_ids": ["missing-id"]}, forward=True)[0] and len(h.calls) == 1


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
    if fault:
        assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
    else:
        assert ok
        [call] = h.calls
        occasion = _bundle(call["user_prompt"])["occasion"]
        assert occasion["wake_projection"]["no_visible_events_in_this_window_at"] == [["telegram", "891", "721", ""]]
        assert occasion["sources"][0]["addressed_exchange"] == []
        assert "Rule of the quiet destination." in call["user_prompt"] and OWNER in call["user_prompt"]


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
    assert "Visible in the topic." in prompt and "Replies to message 499" in prompt and "quote not verified" in prompt
    assert "fixture-multiline-secret-" not in prompt and "Never sent raw" not in prompt
    # A copy of the parent in the event is not the visible exact row for a call which itself replies to it.
    assert not h.check({**args, "reply_to_message_id": "499"}, declaration=TELEGRAM)[0] and len(h.calls) == 1


@pytest.mark.parametrize("ambiguous", (False, True))
def test_slack_thread_and_gesture_reuse_the_bound_call_not_the_feed(wake, monkeypatch, ambiguous):
    h = wake
    original = h.module.fit_addressed_wake

    def fit(*args):
        def cannot_reread(*_a, **_kw):
            pytest.fail("Addressed fitting re-read Places instead of using the check's binding.")

        with monkeypatch.context() as late:
            late.setattr(places, "places_of_connector", cannot_reread)
            return original(*args)

    monkeypatch.setattr(h.module, "fit_addressed_wake", fit)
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
        assert h.check(args, declaration=declaration)[0] is (not ambiguous)
    if ambiguous:
        assert not h.calls  # every row in the feed was A; this is not evidence that the tool chose A
    else:
        assert len(h.calls) == 2
        for call in h.calls:
            prompt = call["user_prompt"]
            assert "Slack parent" in prompt and "row:100@" in prompt and "row:111@" in prompt
            assert prompt.count("Slack continuation") == 2 and "place_witnesses" not in prompt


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
        assert any(row.get("wake_projection", {}).get("cause") == "addressed_input_too_large" for row in h.events)
        return
    [call] = h.calls
    prompt = call["user_prompt"]
    assert prompt.count("Keep the private premise here.") == 1 and len(prompt.encode()) < 512_000
    bundle = _bundle(prompt)
    place_map = bundle["occasion"]["wake_projection"]["place_map"]
    notes = [note for note in bundle["standing_delegation"]["place_notes"] if note.get("circle_id") == shared["circle_id"]]
    assert {note["placed_by"] for note in notes} == {places.AUTHOR_OWNER, places.AUTHOR_OUROBOROS}
    assert {note["standing_delegation"] for note in notes} == {True, False}
    assert len({note["place_id"] for note in notes}) == 2 and "Exact premises at C" in prompt and "Exact premises at D" in prompt
    [index] = [i for i, entry in enumerate(place_map) if isinstance(entry, dict) and entry.get("text") == rule]
    assert all(note["host_given_once_at"] == {"text": f"occasion.wake_projection.place_map[{index}].text"}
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

    def prepare_snapshot():
        if snapshot == "error":
            raise OSError("Synthetic mask setup failure.")
        return () if snapshot == "empty" else ("fixture-previous-value",)

    monkeypatch.setattr(h.module, "configured_secret_values", lambda: (SECRET, long_value))
    with monkeypatch.context() as failed:
        failed.setattr(h.module, "configured_secret_values", prepare_snapshot)
        bound = h.prepare(form=form)
    original = h.ctx.messages[1]["content"]
    assert h.check()[0]
    [call] = h.calls
    occasion = _bundle(call["user_prompt"])["occasion"]
    assert "wake_projection" not in occasion and OWNER in call["user_prompt"]
    assert ("Public premise" if form is None else bound["source"]["sha256"]) in call["user_prompt"]
    content = occasion["sources"][0]["content"]
    before = {label: next(line for line in original.splitlines() if f"- owner card {label} on task " in line)
              for label in questions}
    assert "fixture-multiline-secret-first fixture-multiline-secret-second" in before["normalized"].rsplit("; question: ", 1)[1]
    assert "fixture-clipped" in before["clipped"] and "tail not shown" not in before["clipped"]
    for label in ("normalized", "clipped"):
        prefix = before[label].rsplit("; question: ", 1)[0] + "; question: "
        assert next(line for line in content.splitlines() if line.startswith(prefix)) == prefix + "[preview masked]"
    assert all(before[label] in content.splitlines() for label in ("ordinary", "blank"))
    assert owner_words in content and h.ctx.messages[1]["content"] == h.ctx._owner_directives[0]["content"] == original
    retained = read_actor_source_bytes(h.root, "work", bound["source"])
    assert set(before.values()) <= {json.loads(row).get("line") for row in retained.splitlines()}
    assert "fixture-" not in json.dumps(bound["question_lossy_rows"])
    if snapshot == "error":
        assert "safety_source" not in bound


@pytest.mark.parametrize("fault,cause", [
    ("", ""), ("missing_place", "call_account_not_unique"), ("missing_exchange", "addressed_exchange_missing"),
    ("uncovered_selector", "call_addresses_not_complete"), ("wrong_topic", "call_addresses_not_complete"),
    ("different_account", "call_addresses_not_complete"), ("distinct_rule", "addressed_input_too_large"),
    ("implicit_account", ""), ("mixed_implicit_account", "call_audience_route_disagrees"),
    ("mixed_implicit_provider", "call_audience_route_disagrees"), ("separate_source", ""),
])
def test_grouped_recipient_targets_keep_the_primary_and_each_proved_touch(wake, fault, cause):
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
    if cause:
        ok, message = h.check(args, declaration=declaration)
        assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
        assert any(row.get("wake_projection", {}).get("cause") == cause for row in h.events)
        return
    h.replies.append({"status": "DANGEROUS", "reason": "Synthetic flag still stands."})
    ok, message = h.check(args, declaration=declaration)
    assert not ok and "Synthetic flag still stands." in message
    [call] = h.calls
    prompt = call["user_prompt"]
    checked = _bundle(prompt)
    assert prompt.count("Rule for both recipient fields.") == 1 and len(prompt.encode()) <= 512_000
    assert checked["subject"]["place"]["targets"] == expected_targets
    assert {row["argument"]: (row["match"], row["place_id"])
            for row in checked["subject"]["place"]["touches"]} == expected_touches
    exchange = checked["occasion"]["sources"][0]["addressed_exchange"]
    assert [(row["message"], row["route"]) for row in exchange] == [
        ("root", ["slack", "A", "GROUP", ""]), ("to-event", ["slack", "A", "peer@x", ""]),
        ("cc-event", ["slack", "A", "other@x", ""]), ("reply", ["slack", "A", "GROUP", "root"])] + (
            [("supplied", ["slack", "B", "source", ""])] if fault == "separate_source" else [])
    notes = {row["place_id"]: row for row in checked["standing_delegation"]["place_notes"] if row.get("circle_id")}
    assert set(notes) == set(peers.values()) and not notes[peers["Cc"]]["standing_delegation"]
    assert all("host_given_once_at" in row for row in notes.values())
    name, descriptor = declaration
    places.edit_place(h.root, peers["Cc"], "set_state", author=places.AUTHOR_OWNER, state="paused")
    assert "Cc is Paused" in place_guard.dispatch_refusal(h.ctx, name, args, ext_tool=descriptor)


@pytest.mark.parametrize("form", (None, "projection_text", "pointer_text"), ids=("whole", "projection", "pointer"))
@pytest.mark.parametrize("legacy", (False, True), ids=("current-rows", "legacy-rows"))
def test_ordinary_wake_masks_only_its_rendered_card_question_previews(wake, form, legacy):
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
    if legacy:
        bound.pop("question_lossy_rows", None)
        bound.pop("question_mask_stamp", None)
    original = h.ctx.messages[1]["content"]
    assert h.check()[0]
    [call] = h.calls
    occasion = _bundle(call["user_prompt"])["occasion"]
    assert "wake_projection" not in occasion and OWNER in call["user_prompt"]
    content = occasion["sources"][0]["content"]
    assert h.ctx.messages[1]["content"] == original == h.ctx._owner_directives[0]["content"]
    if form == "pointer_text":
        assert "asking-task" not in original and content == original
        return
    assert f"question: Вопрос {squashed} visible suffix." in original
    expected = [line.rsplit("; question: ", 1)[0] + "; question: " + ending for label, ending in (
        ("short", "Вопрос *** visible suffix."), ("long", "[preview masked]"),
    ) for line in original.splitlines() if f"- owner card {label} on task " in line]
    # Same flattened bytes in the explicit answer are not another question preview. The full text and its
    # bound projection each contain precisely these two original lines, with only their preview changed.
    assert len(expected) == 2 and all(line in content.splitlines() for line in expected)
    assert content.count(owner_words) == original.count(owner_words) == 2


@pytest.mark.parametrize("tool,args", [("run_script", {"script": "print('fixture')"}),
                                       ("start_task", {"title": "Check", "objective": "Read provided notes", "mine": True})])
def test_unbound_script_and_start_still_get_a_reading_with_the_gap(wake, tool, args):
    h = wake
    _conversation(h)
    h.prepare()
    assert h.check(args, tool=tool)[0]
    call, = h.calls
    prompt = call["user_prompt"]
    assert not _bundle(prompt)["occasion"]["sources"][0]["addressed_exchange"]
    assert "not evidence of who requested" in prompt and OWNER in prompt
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
    assert not ok and not h.calls and "SAFETY_UNAVAILABLE" in message
    held = next(e for e in h.events if e["type"] == "safety_hold")
    assert held["hold"] == "TOO_LARGE" and held["sizes"]["bytes"] > 512_000
    if fault == "required_overflow":
        assert held["wake_projection"]["attempted_bytes"] > 512_000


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
    assert not ok and "standing objection" in message and len(h.calls) == 1


def test_json_repair_and_second_check_keep_the_same_capture(wake):
    h = wake
    _conversation(h)
    h.prepare()
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    h.replies.extend(["not JSON", {"status": "DANGEROUS", "reason": "First flag."},
                      {"status": "DANGEROUS", "reason": "Second flag."}])
    ok, message = h.check({"channel": "C", "thread": "parent", "text": "A reply."})
    assert not ok and "an addressed wake overview and its visible exchange" in message
    assert [row["call_type"] for row in h.calls] == ["safety_supervisor", "safety_supervisor_repair", "safety_second_check"]
    assert all(_bundle(row["user_prompt"]) == _bundle(h.calls[0]["user_prompt"]) for row in h.calls[1:])


def test_first_reading_that_fit_never_shortens_just_for_json_repair(wake, monkeypatch):
    h = wake
    _conversation(h, extra_size=100)
    h.prepare()
    original = h.module.fit_check_prompt

    def repair_overflow(render, capture, budget, **kw):
        return original(render, capture, 10 if kw.get("around") else budget, **kw)

    monkeypatch.setattr(h.module, "fit_check_prompt", repair_overflow)
    h.replies.append("not JSON")
    ok, message = h.check()
    assert not ok and "only its repair retry" in message.lower()
    assert len(h.calls) == 1
    assert not any(row["type"] == "safety_wake_first_prompt_fitted" for row in h.events)
