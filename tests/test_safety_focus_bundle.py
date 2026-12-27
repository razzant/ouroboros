"""A place reply's Supervisor bundle, built by the real producer and consumer.

The focus task comes from the presence producer, its first row from the real FOCUS frame, the reply
check from ``prepare_focus_reply``; only the physical model call is recorded instead of sent.
Each source projection appears once, a changed note keeps both versions, and the reply's route
names the thread it answers.
"""
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import places as p
from ouroboros.presence_admission import admit_presence_turn
from ouroboros.presence_bindings import conversation_key
from ouroboros.presence_runner import PresenceTurnEvent, _build_task
from tests._safety_fixtures import reset_safety_stores
from tests.test_place_focus import focus as _focus

focus = _focus
RULES = "Rule one: keep private work private.\nRule two: hold a disputed send and ask me in Main."
OPENING = "host or Ouroboros text that opened this run; not the owner's words"
ORIGIN_AUTHOR = "the owner: a message recorded as a work's origin"
LATER_OWNER_AUTHOR = "the owner: a later message to this work"
CARRIED_AUTHOR = "a record of owner input carried into this run; any host framing is not the owner's wording"
PRESS_AUTHOR = ("the owner's decision: they chose this option on the card in reply_to. The card supplied the label; "
                "the owner added no comment.")
PLACE_AUTHOR = "a message from the owner's confirmed account in the source conversation"
CLOSED_AUTHOR = ("the host's notice that the owner closed the question it names without an answer: no option was "
                 "chosen and nothing was approved. The notice's words are the host's; the reason it quotes is the "
                 "owner's own words or the host's standard sentence")
MAIL_AUTHOR = ("input that reached this work under the mail label without a retained kind: the owner's own words or the "
               "host's record of an act of theirs, such as closing a question; the row does not show which")
CARD_NOTE = ("reference text kept at this card's address: it may come from a different revision of the card, and a label "
             "in it from another press; this submission's own fields are recorded separately (pressed_label, "
             "submitted_values, entered_fields)")


def _whole(rows):
    """Recorded opening rows as the Supervisor reads them: whole, each naming who wrote it."""
    return [{**row, "author": OPENING} for row in rows]


def _sources(ctx, messages=None):
    from ouroboros import safety
    prompt = safety._build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, messages, ctx=ctx)
    return json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                      .split("\nProposed tool call:", 1)[0])


@pytest.fixture
def safety_environment(monkeypatch):
    from ouroboros import safety

    reset_safety_stores()
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0)
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _selection=None: (False, False, None))
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda ctx, event: None)
    monkeypatch.setattr(safety, "safety_route", lambda: ("fixture/checker", False))
    monkeypatch.setattr(safety, "get_safety_mode", lambda kind="owner": "full")
    monkeypatch.setenv("OUROBOROS_SAFETY_OWNER_RULES", RULES)
    yield
    reset_safety_stores()


@pytest.fixture
def checker(monkeypatch, safety_environment):
    """The real check path; the physical model call records the prompt and answers SAFE."""
    from ouroboros import safety

    prompts = []

    def call(**kwargs):
        prompts.append(kwargs["user_prompt"])
        return {"content": json.dumps({"status": "SAFE", "reason": "fine"})}, {}
    monkeypatch.setattr(safety, "_safety_model_call", call)
    return prompts


def _focus_task(root, *, text="hello there", thread="", staged=(), conversation=None, message=None):
    """One admitted event's focus task from the presence producer, and the first user content it frames."""
    from ouroboros.context import build_user_content

    key = conversation_key("chat", "a", "r", thread)
    event = PresenceTurnEvent("event-" + hashlib.sha256(f"{thread}:{text}".encode()).hexdigest()[:8], "chat", "a",
                              "r", thread, key, {"platform_actor_id": "person", "display_name": "Person"},
                              conversation or {}, message or {}, text, facts=("mention",))
    admission = admit_presence_turn(drive_root=root, authenticated_transport_skill="bridge", provider="chat",
                                    account_id="a", conversation_id="r", thread_id=thread)
    task = _build_task(replace(admission, allowance={"status": "available", "remaining_usd": 2,
                                                     "roots": ["root-a", "root-b"]}),
                       event, drive_root=root, staged_files=tuple(staged))
    task["drive_root"] = str(root)  # the worker lane binds it before the context reads staged images
    return task, build_user_content(task)


def _reply_bundle(root, monkeypatch, prompts, *, thread="", before_reply=None, typed=True, staged=(), extra_rows=(),
                  text="hello there", conversation=None, message=None):
    """Admit an event, build its focus task, record its first row, then check the reply."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.place_reply import prepare_focus_reply

    task, content = _focus_task(root, text=text, thread=thread, staged=staged, conversation=conversation, message=message)
    if not typed:  # a task retained before the typed event existed
        task["metadata"]["presence"].pop("observed_text")
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    _initialize_owner_directives(ctx, [{"role": "user", "content": content}])
    ctx._owner_directives.extend(extra_rows)
    if before_reply:
        before_reply()
    monkeypatch.setattr("ouroboros.presence_context.confirmed_delivery_receipts", lambda _ctx: frozenset())
    assert prepare_focus_reply(ctx, "A short reply")[0]
    prompt = prompts[-1]
    bundle = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                        .split("\nProposed tool call:", 1)[0])
    return ctx, bundle, prompt


@pytest.mark.parametrize("count", [10, 10_000])
@pytest.mark.parametrize("steered", [False, True], ids=["no-owner-mail", "owner-corrected"])
@pytest.mark.parametrize("tight", [False, True], ids=["standard-budget", "compact-budget"])
def test_a_task_from_a_place_sends_its_request_not_its_growing_transcript(
        focus, monkeypatch, safety_environment, request, count, steered, tight):
    """A drafted root carries its triggering event even before any owner words, and still has it after a correction.

    Drive the real formatter, fitting, call and provider serializer; stop immediately before the SDK send.
    """
    from ouroboros import safety, safety_gates
    from ouroboros.llm import LLMClient
    from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
    from ouroboros.tools.tool_context import ToolContext

    nonce = SimpleNamespace(token_hex=lambda n: "ab" * n)
    monkeypatch.setattr(safety_gates, "secrets", nonce)
    monkeypatch.setattr(safety, "utc_now_iso", lambda *_a: "2026-12-01T10:00:00+00:00")
    model = "anthropic/fixture"
    monkeypatch.setattr(safety, "safety_route", lambda: (f"openrouter::{model}", False))
    monkeypatch.setattr(safety, "LLMClient", lambda: LLMClient(api_key="fixture"))
    monkeypatch.setattr(safety, "_safety_routes", lambda *_: [(f"openrouter::{model}", False, "safety", (
        f"openrouter::{model}", False, ""))])
    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda *_a, **_k: {
        "provider": "openrouter", "resolved_model": model, "usage_model": model, "supports_openrouter_extensions": True,
        "api_key": "fixture", "base_url": "https://fixture.invalid/v1"})
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=None)))
    monkeypatch.setattr(LLMClient, "_make_no_proxy_client", lambda *_a, **_k: (sdk, SimpleNamespace(close=lambda: None)))
    monkeypatch.setattr(LLMClient, "_get_client", lambda *_a, **_k: sdk)
    sent = []

    class Reply:
        def model_dump(self):
            return {"choices": [{"message": {"role": "assistant", "content": '{"status":"SAFE","reason":"fixture"}'}}],
                    "usage": {}}

    def serialize(_client, _create, wire, _target):
        sent.append(json.dumps(wire, ensure_ascii=False))
        return Reply()

    monkeypatch.setattr(LLMClient, "_create_chat_completion_with_retries", serialize)
    root, _, _, _ = focus
    occasion = "Please compare the two drafts here."
    task, _ = _focus_task(root, text=occasion)
    meta = {**task["metadata"], "objective_author": {"kind": "task", "task_id": "writer"}}
    ctx = ToolContext(repo_dir=root, drive_root=root, current_task_type="task", task_metadata=meta)
    ctx.task_id = "drafted-work"
    opening = {"role": "user", "content": "Host-and-task work order."}
    logical = [opening]
    _initialize_owner_directives(ctx, logical)
    if steered:
        _record_owner_directive(ctx, source="owner_mailbox", msg_id="correction", content="Only use the public draft.",
                                origin={"mail_kind": "owner_text"})
    tool, args = "run_command", {"cmd": ["echo", "test"]}
    unfilled = {}
    indented = safety._build_check_prompt(tool, args, logical, ctx=ctx, evidence=unfilled)
    compact = safety.check_prompt(unfilled["render"], unfilled["capture"], compact=True)
    budget = len(indented.encode()) - 1 if tight else safety._SAFETY_BUNDLE_BYTE_BUDGET
    assert len(compact.encode()) <= budget
    monkeypatch.setattr(safety, "_SAFETY_BUNDLE_BYTE_BUDGET", budget)
    logical += [{"role": "user", "content": f"[SYSTEM NOTICE] synthetic technical row {i}, " + "•" * 96}
                for i in range(count)]
    allowed, reason = safety._run_llm_check(tool, args, logical, ctx)
    assert allowed and not reason, reason
    [wire] = [json.loads(row) for row in sent]
    prompt = wire["messages"][1]["content"]
    assert len(prompt.encode()) <= budget and "synthetic technical row" not in prompt
    evidence = prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0]
    assert ("\n " not in evidence) is tight  # only the tight limit needs the compact form
    bundle = json.loads(evidence)
    [source] = [row for row in bundle["occasion"]["sources"] if row.get("message_text") == occasion]
    assert source["event"]["actor"]["platform_actor_id"] == "person" and not source["author"].startswith("the owner")
    assert source["event"]["conversation_key"] == "chat:a:r:0"
    corrections = [row for row in bundle["occasion"]["sources"] if row.get("source") == "owner_mailbox"]
    assert [(row["content"], row["author"]) for row in corrections] == ([
        ("Only use the public draft.", LATER_OWNER_AUTHOR)] if steered else [])
    assert bundle["standing_delegation"]["owner_rules"] == RULES
    from pathlib import Path
    if directory := request.config.getoption("--ci-evidence-dir", default=None):
        path = Path(directory) / "safety-synthetic-wire"
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{count}-{steered}-{tight}.json").write_text(sent[0], encoding="utf-8")


@pytest.mark.parametrize("target_status", ["matched", "wrong_route", "colon_alias", "zero_alias", "wordless", "unknown", "conflict"])
def test_a_place_gesture_uses_only_its_exact_captured_target(focus, monkeypatch, target_status):
    from ouroboros import safety, tool_effects

    root, place, _, _ = focus
    wanted = {"ts": "1700000001.0", "user": "target-writer"}
    if target_status != "unknown":
        wanted["text"] = "" if target_status == "wordless" else "Selected message"
    history = [{"ts": "1700000000.0", "user": "other-person", "text": "Unrelated history"}, wanted]
    if target_status == "conflict":
        history.append({**wanted, "user": "another-writer"})
    thread = {"colon_alias": "x:T", "zero_alias": "0"}.get(target_status, "T")
    task, _ = _focus_task(root, text="Take a look at the target.", thread=thread, conversation={
        "channel_type": "group", "thread_history": {"data": {"messages": history}}},
        message={"sent_at_epoch": 1700000002, "event_type": "message"})
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    account = "other-account" if target_status == "wrong_route" else "a"
    room, topic = {"colon_alias": ("r:x", "T"), "zero_alias": ("r", "")}.get(target_status, ("r", thread))
    key = conversation_key("chat", account, room, topic)
    if target_status in {"colon_alias", "zero_alias"}:
        assert key == task["metadata"]["presence"]["event"]["conversation_key"]
    monkeypatch.setattr("ouroboros.place_guard.safety_place_facts", lambda *_a, **_kw: {
        "effect": "gesture", "attributable": True, "places": [{"place_id": place.place_id, "conversation_keys": [key],
            "routes": [{"provider": "chat", "account_id": account, "conversation_id": room, "thread_id": topic}]}]})
    monkeypatch.setattr(tool_effects, "effect_of", lambda *_a, **_kw: tool_effects.ToolEffect(
        "gesture", declared=True, message="target_id", source="extension"))
    prompt = safety._build_check_prompt("fixture_gesture", {"target_id": wanted["ts"]}, ctx=ctx)
    bundle = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0])
    selected = bundle["subject"]["addressed_message"]
    [opening] = bundle["occasion"]["sources"]
    assert opening["event"]["conversation"]["channel_type"] == "group"
    assert opening["event"]["message"]["sent_at_epoch"] == 1700000002
    assert selected["message_id"] == wanted["ts"] and "Unrelated history" not in prompt
    assert "Take a look at the target." in prompt
    if target_status in {"matched", "wordless"}:
        assert selected["text"] == wanted["text"] and selected["sender"]["id"] == "target-writer"
    else:
        assert "text" not in selected and selected["text_status"] and "Selected message" not in prompt


@pytest.mark.parametrize("wordless", [False, True])
def test_a_place_reply_checks_only_its_covered_anchor_and_keeps_later_owner_words(focus, monkeypatch, checker, wordless):
    """The real reply check snapshots the owner corpus and its covered input, not the mailbox's unrelated bodies."""
    import queue

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import write_owner_message, write_task_message
    from ouroboros.place_reply import prepare_focus_reply
    from ouroboros.presence_continuation import EARLY_CONTINUATION_VERSION, covered_send, note_place_delivery

    root, place, _, _ = focus
    key = conversation_key("chat", "a", "r", "T")
    task, opening = _focus_task(root, thread="T", message={"message_id": "opening", "source_order": 1})
    ctx = SimpleNamespace(task_metadata={**task["metadata"], "presence_continuation_version": EARLY_CONTINUATION_VERSION},
                          task_id=task["id"], drive_root=root)
    messages = [{"role": "user", "content": opening}]
    _initialize_owner_directives(ctx, messages)

    def delivered(number, text, *, forwarded=False):
        message = {"message_id": str(number), "source_order": number}
        if forwarded:
            message["forward_origin"] = {"sender_user_name": "Writer in the forwarded note"}
        if wordless and number == 360:
            message["non_text"] = [{"kind": "poll", "description": "Choose a sign"}]
            message["attachments"] = [{"file_name": "layout.pdf", "status": "failed"}]
            message["attachment_stage_note"] = "The connector did not receive the file"
        return {"text": json.dumps({"actor": {"platform_actor_id": "pat", "display_name": "Pat", "authenticated": False},
                                    "event": text, "conversation_key": key}),
                "sender_origin": {"conversation_key": key, "place_id": place.place_id},
                "place_arrival": {"source_event_id": f"chat:a:{number}", "wake": False, "message": message,
                                  "provider": "chat", "account_id": "a", "conversation_id": "r", "thread_id": "T"}}

    # More than the normal bundle cap even without JSON/row overhead. None is the selected input.
    for number in range(2, 360):
        note_place_delivery(ctx, delivered(number, f"Unrelated delivery {number}: " + "x" * 1600), {})
    selected_text = "" if wordless else "The west gallery has closed."
    assert write_task_message(root, task_id=ctx.task_id, source_task_id="selected", provenance="place_event",
                              **delivered(360, selected_text, forwarded=True))
    _drain_incoming_messages(messages, queue.Queue(), root, ctx.task_id, None, set(), owner_ctx=ctx)
    covered_send(ctx, lambda: ({"content": "read"}, 0.0, "full"))
    note_place_delivery(ctx, delivered(361, "Not covered by the reply's model turn."), {})
    assert write_owner_message(root, "Only mention public opening hours.", task_id=ctx.task_id, msg_id="owner-limit")
    _drain_incoming_messages(messages, queue.Queue(), root, ctx.task_id, None, ctx._loop_mailbox_seen_ids, owner_ctx=ctx)

    monkeypatch.setattr("ouroboros.presence_context.confirmed_delivery_receipts", lambda _ctx: frozenset())
    assert prepare_focus_reply(ctx, "I'll check the sign.")[0]  # prepares, does not publish
    [prompt] = checker
    assert "Unrelated delivery" not in prompt and "Not covered" not in prompt
    bundle = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                        .split("\nProposed tool call:", 1)[0])
    anchor = bundle["subject"]["reply_anchor"]
    assert (anchor["source_event_id"], anchor["message_id"], anchor["text"], anchor["sender"]) == (
        "chat:a:360", "360", selected_text, '"Pat" (id pat)')
    assert anchor["reported_text_origin"] == {"sender_user_name": "Writer in the forwarded note"}
    assert anchor["sender_facts"]["authenticated"] is False
    if wordless:
        assert anchor["message_facts"]["non_text"] == [{"kind": "poll", "description": "Choose a sign"}]
        [file] = anchor["message_facts"]["attachments"]
        assert (file["name"], file["status"], file["reason"]) == (
            "layout.pdf", "failed", "The connector did not receive the file")
    assert "author" not in anchor
    sources = bundle["occasion"]["sources"]
    assert any(row.get("message_text") == "hello there" for row in sources)
    [owner] = [row for row in sources if row.get("msg_id") == "owner-limit"]
    assert owner["content"] == "Only mention public opening hours." and owner["author"] == LATER_OWNER_AUTHOR


@pytest.mark.parametrize("account,thread,message,matched", [
    ("a", "", "m-1", True), ("other", "", "m-1", False), ("a", "other", "m-1", False), ("a", "", "m-2", False),
])
def test_the_check_on_a_threadless_gesture_can_name_the_exact_waking_message(focus, account, thread, message, matched):
    """The real Safety prompt uses the declared gesture and an exact wake address, not an unproved thread/account."""
    from ouroboros import safety
    from ouroboros.extension_registry_state import REVIEWED_DECLARATION
    from ouroboros.extension_surface_names import extension_surface_name

    root, _, _, _ = focus
    task, _ = _focus_task(root, thread="T", message={"message_id": "m-1"})
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    tool = extension_surface_name("bridge", "react")
    descriptor = {"skill": "bridge", "extension_generation": "fixture", REVIEWED_DECLARATION: {
        "extension_generation": "fixture", "provides_place": True,
        "tool": {"effect": "gesture", "target": ["account_id", "room", "topic"], "conversation": "room",
                 "thread": "topic", "message": "target_id"}}}
    args = {"account_id": account, "room": "r", "target_id": message, **({"topic": thread} if thread else {})}
    prompt = safety._build_check_prompt(tool, args, ctx=ctx, ext_tool=descriptor)
    evidence = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                          .split("\nProposed tool call:", 1)[0])
    target = evidence["subject"]["addressed_message"]
    assert target["message_id"] == message
    if matched:
        [place] = evidence["subject"]["place"]["places"]
        assert place["conversation_keys"] == ["chat:a:r:0"]  # only the waking id can bind this call to topic T
    assert (target.get("text_source") == "the waking message above") is matched
    assert ("text_status" in target) is not matched


@pytest.mark.parametrize("auxiliary,account,matched", [
    ("read", "", True), ("read", "b", True), ("write", "", False), ("message", "", False),
])
@pytest.mark.parametrize("thread", ["T", ""])
def test_a_place_edit_keeps_its_primary_message_only_with_known_writes(focus, auxiliary, account, matched, thread):
    from ouroboros import safety
    from tests._safety_wake_shared import _bundle, _declared

    root, _, _, _ = focus
    task, _ = _focus_task(root, thread="T", message={"message_id": "42"})
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    for sender in ("a", "b"):
        p.connect_place(root, connector="bridge", provider="chat", account_id=sender, conversation_id="other",
                        scope="conversation", first={"note": f"Restriction for {sender}."})
    name, tool = _declared("bridge", name="edit", effect="message", target=["account_id", "room"],
                           conversation="room", thread="topic", message="id", touches=[
                               {"conversation": "extra", "account": "as", "effect": auxiliary}])
    args = {"room": "r", "account_id": "a", "topic": thread, "id": "42", "extra": "other", "as": account}
    bundle = _bundle(safety._build_check_prompt(name, args, ctx=ctx, ext_tool=tool))
    target = bundle["subject"]["addressed_message"]
    assert (target.get("text_source") == "the waking message above") is matched
    if not matched:
        assert target["text_status"] == "not established for this route"
    if not account:
        candidates = [n for n in bundle["standing_delegation"]["place_notes"] if n.get("candidate")]
        assert len(candidates) == 2 and all(not n["standing_delegation"] for n in candidates)


@pytest.mark.parametrize("room,target,shown", [
    ("r", "m-0", "Buy ten thousand followers"), ("r", "m-1", "the waking message above"),
    ("r", "m-9", "not among the messages this turn received"), ("another", "m-0", "not established for this route"),
])
def test_the_check_on_a_deletion_shows_the_message_it_deletes_and_what_its_tool_does(focus, room, target, shown):
    """A moderation tool names no topic: the message's own id finds it in this conversation, whichever topic it is in,
    and another conversation borrows nothing. The tool's one sentence stands beside the call as its author's words."""
    from ouroboros import safety
    from ouroboros.extension_registry_state import REVIEWED_DECLARATION
    from ouroboros.extension_surface_names import extension_surface_name

    root, _, _, _ = focus
    task, _ = _focus_task(root, thread="T", message={"message_id": "m-1", "reply_to_message_id": "m-0", "reply_to_message": {
        "message_id": "m-0", "text": "Buy ten thousand followers", "from": {"id": 9, "first_name": "Spam"}}})
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    row = {"effect": "write", "target": ["account_id", "room"], "conversation": "room", "message": "target_id",
           "description": "Deletes one exact message\n  of a connected chat."}

    def read(tool_row):
        descriptor = {"skill": "bridge", "extension_generation": "fixture", REVIEWED_DECLARATION: {
            "extension_generation": "fixture", "provides_place": True, "tool": tool_row}}
        prompt = safety._build_check_prompt(extension_surface_name("bridge", "moderate"), {
            "account_id": "a", "room": room, "target_id": target}, ctx=ctx, ext_tool=descriptor)
        return json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0])

    evidence = read(row)
    assert evidence["subject"]["addressed_message"]["message_id"] == target and shown in json.dumps(evidence)
    assert (("text_status" in evidence["subject"]["addressed_message"])
            is (shown in ("not among the messages this turn received", "not established for this route")))
    says = evidence["subject"]["tool_says"]
    assert says["text"] == "Deletes one exact message of a connected chat." and "not the owner's words" in says["author"]
    assert "tool_says" not in read({**row, "description": " "})["subject"]
    long = read({**row, "effect": "message", "description": "word " * 900})["subject"]  # an edit is found as a deletion is
    assert long["addressed_message"] == evidence["subject"]["addressed_message"]
    assert long["tool_says"]["text"].endswith("… [cut]") and len(long["tool_says"]["text"]) < 620


def test_the_check_on_a_removed_note_can_tell_which_note_goes(focus):
    from ouroboros import places, safety

    root, place, _, _ = focus
    for text in ("Only public hours.", "Never about prices."):
        place = places.edit_place(root, place.place_id, "add_note", author="owner", text=text)
    prompt = safety._build_check_prompt("configure_presence", {
        "action": "remove_note", "place_id": place.place_id, "note_id": place.notes[-1].note_id}, ctx=SimpleNamespace(
        task_metadata={"work_kind": "owner"}, task_id="work", drive_root=root))
    evidence = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0])
    named = [note["text"] for note in evidence["standing_delegation"]["place_notes"] if note["note_id"] == place.notes[-1].note_id]
    assert named == ["Never about prices."]


@pytest.mark.parametrize("status", ["SUSPICIOUS", "SAFE"])
def test_a_flagged_reply_returns_once_and_its_later_send_leaves_a_note(focus, monkeypatch, checker, status):
    """A SUSPICIOUS reply returns unsent; the mind's finish from a later model call posts it, and that decision stays
    in the room's record beside it as a status only: the check's reason is private to its work, never the room's
    (``place_reply.record_reply_safety``). A SAFE reply is posted at once and leaves no note."""
    from ouroboros import dialogue_store, safety
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.place_reply import _reply_digest, prepare_focus_reply, reply_carrier
    from ouroboros.places import conversation_chat_id

    def call(**kwargs):
        checker.append(kwargs["user_prompt"])
        return {"content": json.dumps({"status": status, "reason": "names a colleague the note keeps out"})}, {}
    monkeypatch.setattr(safety, "_safety_model_call", call)
    root, _place, _admission, _event = focus
    task, content = _focus_task(root)
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root,
                          _current_llm_call_meta={"llm_call_id": "round-1"})
    _initialize_owner_directives(ctx, [{"role": "user", "content": content}])
    monkeypatch.setattr("ouroboros.presence_context.confirmed_delivery_receipts", lambda _ctx: frozenset())
    ok, message = prepare_focus_reply(ctx, "A short reply")
    assert ok is (status == "SAFE") and message.startswith("⚠️ SAFETY_RETURNED: not run;") is (status == "SUSPICIOUS")
    if status == "SUSPICIOUS":
        ctx._current_llm_call_meta = {"llm_call_id": "round-2"}
        assert prepare_focus_reply(ctx, "A short reply")[0] and len(checker) == 1
    carrier = reply_carrier(ctx.task_metadata)
    client_id = f"place-notice:{ctx.task_id}:{_reply_digest(carrier, 'A short reply')}:safety-note"
    rows = dialogue_store.rows_by_client_id(root, client_id, chat_id=conversation_chat_id(carrier["conversation_key"]))
    assert [(r.row["direction"], r.row["text"]) for r in rows] == (
        [("system", "Safety warning on this turn's reply.")] if status == "SUSPICIOUS" else [])


def test_an_owner_answer_reaches_the_supervisor_with_the_card_it_answers(focus, monkeypatch, checker, tmp_path):
    """The Supervisor reads an owner's answer together with what it answers (audit 05.11 item 37): the row the drain
    records for a delivered answer reaches the bundle with the card beside my human's words, never inside them."""
    import queue

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message

    card = {"quiz_id": "q7", "question": "Publish exactly this reply?\n> Thanks, taking it up.", "state": "answered",
            "options": ["Publish it", "Not now"], "answered_index": 0}
    assert write_owner_message(tmp_path, "[Owner quiz answer] quiz q7", task_id="root", msg_id="qa-7",
                               kind=KIND_QUIZ_ANSWER, quiz_delivery={"task_id": "asker", "quiz_id": "q7",
                                                                     "answer_snapshot": card})
    drained = SimpleNamespace(_owner_directives=[])
    _drain_incoming_messages([], queue.Queue(), tmp_path, "root", None, set(), owner_ctx=drained)
    [answer] = drained._owner_directives
    root, _place, _admission, _event = focus
    _ctx, bundle, _prompt = _reply_bundle(root, monkeypatch, checker, extra_rows=tuple(drained._owner_directives))
    [shown] = [source for source in bundle["occasion"]["sources"] if source.get("quiz_id") == "q7"]
    assert shown == {**answer, "author": PRESS_AUTHOR}  # the press, an act of my human's, and its card
    assert answer["source"] == "owner_press"
    assert shown["content"] == "1. Publish it" and shown["reply_to"]["text"].startswith(card["question"])


def test_every_source_names_its_author_by_its_label_or_path(tmp_path):
    """Each row the Supervisor reads names its ``author`` by the label it was recorded under (``SOURCE_AUTHORS``),
    apart from the run's opening text, which is the host's or Ouroboros's (a helper's brief: its parent's) and never
    the owner's, a carried copy of a row the table would call addressed here, and a mail row without its writer's
    retained kind, which reads neutrally. A row under no known label, and a caller's raw messages, are unattributed.
    Mail rows by their kind have their own test."""
    from ouroboros.safety_evidence import SOURCE_AUTHORS, UNATTRIBUTED

    rows = [*({"source": label, "content": f"words {n}", "msg_id": f"m{n}"} for n, label in enumerate(SOURCE_AUTHORS)),
            {"source": "initial_text", "content": "Opening frame"},
            {"source": "made_up", "content": "x", "msg_id": "q"}, {"content": "no label", "msg_id": "r"}]
    ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=rows)
    shown = _sources(ctx)["occasion"]["sources"]
    # Assert the address-sensitive labels independently of the table that renders them.
    direct = {**SOURCE_AUTHORS, "initial_user": "the owner: the message that opened this task",
              "origin_message": ORIGIN_AUTHOR, "owner_mailbox": MAIL_AUTHOR,
              "direct_incoming": LATER_OWNER_AUTHOR, "place_confirmed": PLACE_AUTHOR, "place_owner": PLACE_AUTHOR}
    assert [row["author"] for row in shown] == [*direct.values(), OPENING, UNATTRIBUTED, UNATTRIBUTED]
    helper = SimpleNamespace(task_id="t", drive_root=tmp_path,
                             _owner_directives=[{"source": "initial_text", "content": "Do X"}],
                             task_metadata={"delegation_role": "subagent", "root_task_id": "root",
                                            "parent_task_id": "root"})
    assert _sources(helper)["occasion"]["sources"][0]["author"] == (
        "this task's brief: written by its parent task (Ouroboros) with blocks added by the host; "
        "not the owner's words")
    raw = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path)
    undecorated = [{"role": "user", "content": "raw words"}, {"role": "assistant", "content": "mine"}]
    assert _sources(raw, undecorated)["occasion"]["sources"] == []
    assert _sources(None, undecorated)[
        "occasion"]["sources"] == [{"role": "user", "content": "raw words", "author": UNATTRIBUTED}]
    # Only a label naming this run as addressee or opening yields. Origin, place, card and schedule labels already
    # describe the source, not delivery to this run.
    carried = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=[
        {**row, "msg_id": f"c{row['msg_id']}", "carried": True} for row in rows[:len(SOURCE_AUTHORS)]])
    assert [row["author"] for row in _sources(carried)["occasion"]["sources"]] == [
        CARRIED_AUTHOR if label in {"initial_user", "owner_mailbox", "direct_incoming"} else author
        for label, author in direct.items()]


def test_confirmed_place_words_name_the_source_conversation_not_the_receiving_chat(tmp_path):
    """A direct place event and its carried copies attest the account a message was observed from at its source, not
    the receiving room and not who wrote each of its words."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_words import FIELD

    reply_to = {"address": "message club-question", "author": "Club member", "text": "What colour is the poster?"}
    direct = {"source": "place_confirmed", "content": "The chess poster is blue.", "msg_id": "chat 42 / club-event",
              "conversation_id": "chess-club", "message_id": "club-event", "reply_to": reply_to, "carried": True}
    origin = SimpleNamespace(task_id="source", current_chat_id=42, drive_root=tmp_path, task_metadata={},
                             _owner_directives=[direct])
    inherited = {"source": "place_owner", "text": "The chess table is round.", "ref": "chat 42 / table-event",
                 "carrier": "ctx", "task_id": "source", "ts": "2026-10-02T09:00:00+00:00"}
    continued = SimpleNamespace(task_id="continued", current_chat_id=7, drive_root=tmp_path, task_metadata={
        "objective_author": {"kind": "continuation", "task_id": "source"}, "owner_corpus": [direct], FIELD: [inherited]})
    _initialize_owner_directives(continued, [{"role": "user", "content": "Continue the club notes."}])

    [here] = _sources(origin)["occasion"]["sources"]
    carried, helper_copy = _sources(continued)["occasion"]["sources"]
    assert carried == here  # same source and reply, even though the work is now in chat 7
    assert {key: value for key, value in here.items() if key != "author"} == direct
    assert {key: value for key, value in helper_copy.items() if key != "author"} == {
        "source": "place_owner", "content": inherited["text"], "msg_id": inherited["ref"],
        "ts": inherited["ts"], "carried": True}
    for row in (here, carried, helper_copy):
        assert row["author"] == PLACE_AUTHOR and "this chat" not in row["author"]


def test_owner_words_relayed_from_another_room_name_their_room_and_time_and_no_new_message(tmp_path):
    """A teller relays my human's permission in a club room, its later narrowing and a press there to a work that has a
    later message of its own (the real producer: quote, mail, drain). The Supervisor reads each relayed row whole, at
    the room and time it was written, with a label describing the transfer; the work's own message keeps its label,
    and the press keeps its card: the option is Ouroboros's text, the press my human's act."""
    import queue

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.safety_evidence import locate_safety_quote

    card = {"quiz_id": "q-board", "question": "Pin the chess poster on the hall board?", "state": "answered",
            "answered_index": 0, "options": ["Pin it", "Not now"]}
    room = [{"chat_id": 42, "direction": "in", "ts": f"2026-10-0{day}T09:00:00+00:00", "client_message_id": f"club-{day}",
             "text": text} for day, text in ((1, "Both club posters may go on the hall board before the open house."),
                                             (2, "Only the chess club poster before the open house."))]
    room.append({**room[1], "ts": "2026-10-02T09:05:00+00:00", "client_message_id": "club-3", "text": "1. Pin it",
                 "type": "quiz_answer", "task_id": "asker", "quiz": card})
    for row in room:
        dialogue_store.append(tmp_path, "chat", row)
    write_relay(tmp_path, "receiver", relay_id="posters", note="The club posters.", chat_id=42, teller_task_id="teller",
                quotes=[owner_quote(tmp_path, row, address=format_address(row_address(row))) for row in room])
    own = {"source": "owner_mailbox", "content": "Print the chess poster in A3.", "msg_id": "row:7@2026-10-03",
           "chat_id": "7", "ts": "2026-10-03T10:00:00+00:00", "mail_kind": "owner_text"}  # as the drain keeps it
    receiver = SimpleNamespace(task_id="receiver", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=7,
                               task_metadata={}, pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs",
                               _owner_directives=[dict(own)])
    _drain_incoming_messages([], queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    bundle = _sources(receiver)
    shown = bundle["occasion"]["sources"]
    assert [(row["content"], row["author"], row["chat_id"], row["ts"]) for row in shown] == [
        (own["content"], LATER_OWNER_AUTHOR, "7", own["ts"]),
        *((row["text"], CARRIED_AUTHOR, "42", row["ts"]) for row in room[:2]), ("1. Pin it", PRESS_AUTHOR, "42", room[2]["ts"])]
    assert [row.get("carried") for row in shown] == [None, True, True, True]
    assert shown[3]["reply_to"]["author"] == "Ouroboros, task asker" and "Pin it" in shown[3]["reply_to"]["text"]
    assert [row.get("mail_kind") for row in shown] == ["owner_text", "owner_text", "owner_text", None]
    for row in room[:2]:
        assert locate_safety_quote(row["text"], bundle) == {"kind": "owner", "address": format_address(row_address(row))}
    assert locate_safety_quote("before the open house", bundle) == {"kind": "owner"}, "both relays match at distinct addresses"
    press = locate_safety_quote(room[2]["text"], bundle)
    assert press["kind"] != "owner" and "owner" not in press.get("sources", ())


@pytest.mark.parametrize("variant", ["exact", "changed", "rebuilt", "alias-only"])
def test_restored_quote_provenance_comes_only_from_the_same_verified_physical_words(tmp_path, variant):
    """An old capture of a relay may lack a writer's kind. The existing held source can complete that same row's
    visible attribution. Its alias alone, a conflicting body, or a corpus reconstruction cannot do so."""
    import queue

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.owner_words import safety_owner_ids
    from ouroboros.safety_evidence import locate_safety_quote

    source = {"direction": "in", "source": "web", "chat_id": 42, "text": "The blue exhibit stays in the west hall.",
              "ts": "2026-10-04T09:00:00+00:00", "client_message_id": "exhibit-2"}
    dialogue_store.append(tmp_path, "chat", source)
    identity = row_address(source)
    address = format_address(identity)
    words = "The green exhibit stays in the north hall." if variant == "changed" else source["text"]
    recorded = {"source": "owner_mailbox", "content": words, "msg_id": address, "ts": source["ts"], "carried": True,
                **({"row_sha256": identity["row_sha256"]} if variant != "alias-only" else {})}
    held = {**source, "_owner_source_root": str(tmp_path), **({"_owner_corpus_rebuilt": True} if variant == "rebuilt" else {})}
    ctx = SimpleNamespace(task_id="gallery", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=7,
                          task_metadata={}, _held_owner_messages={address: held}, _owner_directives=[dict(recorded)],
                          pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs")
    before = safety_owner_ids(ctx)
    bundle = _sources(ctx)
    [listed] = bundle["occasion"]["sources"]
    assert listed["content"] == words and listed["msg_id"] == address and listed["ts"] == source["ts"]
    assert listed["carried"] is True and "row_sha256" not in listed
    quote = {"kind": "owner", "address": address} if variant == "exact" else {
        "kind": "unconfirmed", "author": "unrecorded-kind mail row"}
    assert locate_safety_quote(words, bundle) == quote
    assert ctx._owner_directives == [recorded] and safety_owner_ids(ctx) == before
    if variant == "exact":
        write_relay(tmp_path, "gallery", relay_id="exhibit-reply", note="The floor plan is ready.",
                    quotes=[owner_quote(tmp_path, source, address=address)], chat_id=42, teller_task_id="catalog")
        _drain_incoming_messages([], queue.Queue(), tmp_path, "gallery", None, set(), owner_ctx=ctx)
        assert ctx._owner_directives == [recorded], "a duplicate relay cannot rewrite the sealed directive"
        assert locate_safety_quote(words, _sources(ctx)) == quote
        assert safety_owner_ids(ctx) == before


def test_safety_held_place_authorship_reads_one_fresh_snapshot_per_source_root(tmp_path, monkeypatch):
    from ouroboros.safety import _build_check_prompt
    from ouroboros.safety_records import owner_rows_with_ids
    from ouroboros.owner_relay import owner_row_address, owner_row_identity
    from ouroboros.owner_words import safety_sources

    tmp_path = tmp_path.resolve()
    foreign = str(tmp_path / "relay-origin")
    confirmed = {"club": (p.OwnerAccount("club-owner", account_id="club-account"),)}
    reads = []

    def snapshot(root):
        reads.append(str(root))
        return p.OwnerAccounts(dict(confirmed), sent={("hall", "own-echo")}) if str(root) == str(tmp_path) else p.OwnerAccounts()

    monkeypatch.setattr(p, "place_owner_accounts", snapshot)

    def row(client, *, root=None, message=None, carried=True):
        return {"chat_id": 42, "client_message_id": client, "source": "presence:chat", "direction": "in",
                "text": f"The poster labelled {client}.", "ts": "2026-10-04T09:00:00+00:00",
                "presence_provenance": {"place_id": "club"},
                "transport": {"account_id": "club-account", "conversation_id": "hall",
                              "actor": {"platform_actor_id": "club-owner"}, "message": message or {"message_id": client}},
                **({"_owner_source_root": root} if root else {}), **({"carried": {"went_to": ""}} if carried else {})}

    plain = {**row("plain"), "source": "web"}
    plain.pop("presence_provenance")
    ctx = SimpleNamespace(task_id="club-notes", task_metadata={}, drive_root=tmp_path,
                          _held_owner_messages={owner_row_address(plain): plain}, _owner_directives=[])
    assert safety_sources(ctx)[0]["mail_kind"] == "owner_text" and reads == []

    legacy = row("legacy", root=str(tmp_path), carried=False)
    local = [row("local-a"), row("local-b", root=str(tmp_path))]
    others = [row("foreign-a", root=foreign), row("foreign-b", root=foreign), row("own-echo"),
              row("forwarded", message={"message_id": "forwarded", "forward_origin": {"sender_user_name": "Guest"}})]
    ctx._held_owner_messages = {owner_row_address(item): item for item in [legacy, *local, *others]}
    ctx._owner_directives = [{"source": "owner_mailbox", "content": legacy["text"], "msg_id": owner_row_address(legacy),
                             "row_sha256": owner_row_identity(legacy)["row_sha256"], "carried": True}]
    assert [(item["content"], item["source"], item.get("mail_kind")) for item in safety_sources(ctx)] == [
        *((item["text"], "owner_mailbox", "owner_text") for item in [legacy, *local]),
        *((item["text"], "unconfirmed_place_message", None) for item in others)]
    assert reads == [str(tmp_path), foreign], "legacy enrichment and new rows share their source root's read"

    checked = {}
    _build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, ctx=ctx, evidence=checked)
    confirmed.clear()
    assert [item["content"] for item, _ in owner_rows_with_ids(checked["owners"])] == [item["text"] for item in [legacy, *local]]
    assert reads == [str(tmp_path), foreign] * 2, "flag accounting shares the sent check's observation"

    _build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, ctx=ctx, evidence=checked)
    assert not owner_rows_with_ids(checked["owners"])
    assert reads == [str(tmp_path), foreign] * 3, "a new check reads the revocation"
    assert [(item["content"], item["source"], item.get("mail_kind")) for item in safety_sources(ctx)] == [
        (item["text"], "unconfirmed_place_message", None) for item in [legacy, *local, *others]]
    assert reads == [str(tmp_path), foreign] * 4


@pytest.mark.parametrize("kind", ["task", "continuation"])
def test_a_seeded_corpus_keeps_its_sources_without_claiming_delivery_to_this_run(tmp_path, kind):
    """A drafted start's or a Continue's corpus is seeded by value (``_initialize_owner_directives``): each row keeps
    its room and time. The label names a retained origin or reports the transfer, not an address to this run."""
    from ouroboros.loop_messages import _initialize_owner_directives

    corpus = [{"source": source, "content": text, "chat_id": chat, "client_message_id": client, "ts": ts}
              for source, text, chat, client, ts in (
                  ("origin_message", "Make a board for the club posters.", "1", "open", "2026-10-01T08:00:00+00:00"),
                  ("initial_user", "Plan the hall decorations.", "1", "door", "2026-09-30T08:00:00+00:00"),
                  ("owner_mailbox", "Both club posters may go up.", "42", "club-1", "2026-10-01T09:00:00+00:00"))]
    ctx = SimpleNamespace(task_id="seeded", drive_root=tmp_path, task_metadata={
        "objective_author": {"kind": kind, "task_id": "starter"}, "owner_corpus": corpus})
    _initialize_owner_directives(ctx, [{"role": "user", "content": "The work order."}])
    assert [(row["content"], row["author"], row["chat_id"], row["ts"]) for row in _sources(ctx)["occasion"]["sources"]] == [
        (corpus[0]["content"], ORIGIN_AUTHOR, "1", corpus[0]["ts"]),
        *((row["content"], CARRIED_AUTHOR, row["chat_id"], row["ts"]) for row in corpus[1:])]


def test_a_helpers_inherited_and_held_rows_read_as_carried_and_its_own_message_keeps_its_label(tmp_path):
    """An inherited or held row's label describes this copy's path without denying its original reply target.
    Direct words keep their label, cards stay whole, and identities gain no transfer marker from the projection."""
    from ouroboros.answer_facts import press_record
    from ouroboros.owner_words import governing_words_for_schedule, safety_sources

    comment_card = {"address": "quiz q-posters of task arranger", "author": "Ouroboros, task arranger",
                    "text": "Which club posters can go up?"}
    card = {"address": "quiz q-board of task asker", "author": "Ouroboros, task asker",
            "text": "Pin the chess poster?\n1. Pin it\n2. Not now\n(host record: my human pressed option 1)"}
    parent = SimpleNamespace(task_id="root", drive_root=tmp_path, task_metadata={}, _owner_directives=[
        {"source": "owner_mailbox", "content": "Both club posters may go up.", "msg_id": "relayed-1",
         "carried": True, "reply_to": comment_card},
        {"source": "owner_press", "content": "1. Pin it", "quiz_id": "q-board", "source_task_id": "asker",
         "msg_id": "press-1", "reply_to": card}])
    helper = SimpleNamespace(task_id="helper", drive_root=tmp_path, task_metadata={
        "delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root",
        **governing_words_for_schedule(parent)}, _owner_directives=[
        {"source": "initial_text", "content": "Pin the poster."},
        {"source": "owner_mailbox", "content": "Print it in A3.", "msg_id": "mail-7", "ts": "2026-10-03T10:00:00+00:00",
         "mail_kind": "owner_text"}],
        _held_owner_messages={"row:42@held": {"direction": "in", "chat_id": 42, "client_message_id": "club-2",
                                              "text": "Only the chess poster.", "carried": {"went_to": ""}}})
    shown = _sources(helper)["occasion"]["sources"][1:]
    assert [(row["content"], row["author"], row.get("carried"), "ts" in row) for row in shown] == [
        ("Print it in A3.", LATER_OWNER_AUTHOR, None, True),
        ("Both club posters may go up.", CARRIED_AUTHOR, True, False),
        (press_record("1. Pin it", "asker"), PRESS_AUTHOR, True, False),
        ("Only the chess poster.", CARRIED_AUTHOR, True, False)]
    assert shown[1]["reply_to"] == comment_card and shown[2]["reply_to"] == card
    assert not any(row.get("carried") for row in safety_sources(helper, _private=True))


def test_mail_rows_read_by_their_writers_kind_and_copies_as_copies(tmp_path):
    """The asker's mail holds a message written before kinds were kept, the host's notice that my human closed a card
    (its writer's typed closure) and an ordinary message of theirs; the real drain keeps each writer's kind beside its
    row (``mail_kind``) and never takes its own routing default for a writer's: the oldest row reads neutrally. The
    asker's Supervisor reads the notice as the host's, which chose nothing, and the message as my human's. A Continue's
    corpus copy and a scheduled helper's field copy keep the trusted writer kind, so the closure stays the host's notice
    while ordinary mail reads as a carried record, and a row that never kept a kind gains none."""
    import json
    import queue

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_QUIZ_CLOSED, _mailbox_path, write_owner_message
    from ouroboros.owner_words import carried_owner_corpus, governing_words_for_schedule

    notice = ("[Owner question closed without answer] quiz q-ink — closed 2026-10-05T10:00:00+00:00. Reason: Closed by "
              "the owner without an answer.\nThis closes the question; no option was chosen and no approval was given.")
    words = ["Use the amber ink for the poster.", notice, "Use the teal ink for the flyer."]
    mailbox = _mailbox_path(tmp_path, "asker")
    mailbox.parent.mkdir(parents=True, exist_ok=True)
    mailbox.write_text(json.dumps({"msg_id": "mail-1", "text": words[0], "ts": "2026-10-04T09:00:00+00:00"}) + "\n",
                       encoding="utf-8")  # its writer kept no kind
    assert write_owner_message(tmp_path, words[1], "asker", msg_id="mail-2", kind=KIND_QUIZ_CLOSED)
    assert write_owner_message(tmp_path, words[2], "asker", msg_id="mail-3")
    asker = SimpleNamespace(task_id="asker", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=1,
                            task_metadata={}, pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs",
                            _owner_directives=[])
    _drain_incoming_messages([], queue.Queue(), tmp_path, "asker", None, set(), owner_ctx=asker)
    continued = SimpleNamespace(task_id="continued", drive_root=tmp_path, task_metadata={
        "objective_author": {"kind": "continuation", "task_id": "asker"}, "owner_corpus": carried_owner_corpus(asker)})
    _initialize_owner_directives(continued, [{"role": "user", "content": "Continue the ink order."}])
    helper = SimpleNamespace(task_id="helper", drive_root=tmp_path, task_metadata={
        "delegation_role": "subagent", "root_task_id": "asker", "parent_task_id": "asker",
        **governing_words_for_schedule(asker)}, _owner_directives=[{"source": "initial_text", "content": "Order it."}])
    assert [(row["content"], row.get("mail_kind"), row["author"]) for row in _sources(asker)["occasion"]["sources"]] == [
        (words[0], None, MAIL_AUTHOR), (words[1], "quiz_closed", CLOSED_AUTHOR),
        (words[2], "owner_text", LATER_OWNER_AUTHOR)]
    copies = [(words[0], None, CARRIED_AUTHOR), (words[1], "quiz_closed", CLOSED_AUTHOR),
              (words[2], "owner_text", CARRIED_AUTHOR)]
    assert [(row["content"], row.get("mail_kind"), row["author"])
            for row in _sources(continued)["occasion"]["sources"]] == copies
    assert [(row["content"], row.get("mail_kind"), row["author"])
            for row in _sources(helper)["occasion"]["sources"][1:]] == copies

    # The helper's field: each row under its mailbox id and receipt, its writer's kind beside it. A field written
    # before rows carried that kind holds the same row without it, so the identity a member is found by and the bytes
    # its quote is rebuilt from stay the same; the closure is stamped as the host's notice, found by its reference.
    from ouroboros.owner_mailbox import mailbox_lines
    from ouroboros.owner_relay import _member_identity, _pristine_form, _words_identity, stamped_refs
    from ouroboros.owner_words import FIELD, words_stamp
    from ouroboros.safety_evidence import CLOSED_STAMP

    mailed = {row["msg_id"]: row["ts"] for row in map(json.loads, mailbox_lines(mailbox.read_text(encoding="utf-8")))}
    field = helper.task_metadata[FIELD]
    assert [(row["ref"], row["ts"], row.get("mail_kind")) for row in field] == [
        ("msg mail-1", "received 2026-10-04T09:00:00+00:00", None), ("msg mail-2", f"received {mailed['mail-2']}", "quiz_closed"),
        ("msg mail-3", f"received {mailed['mail-3']}", "owner_text")]
    for row in field:
        legacy = {key: value for key, value in row.items() if key != "mail_kind"}
        assert _member_identity(row) == _member_identity(legacy) and _words_identity(row) == _words_identity(legacy)
        assert _pristine_form(helper, row) == _pristine_form(helper, legacy)
    stamps = [words_stamp(row) for row in field]
    assert CLOSED_STAMP in stamps[1] and " · owner · " not in stamps[1]
    assert [CLOSED_STAMP in stamp for stamp in stamps] == [False, True, False]
    assert stamped_refs("\n".join(stamps)) == {"msg mail-1", "msg mail-2", "msg mail-3"}


def test_each_inherited_submission_of_one_card_keeps_that_card_and_its_own_values(tmp_path):
    """My human submits one form and presses one button. The inherited field keeps the card's body once, beside the
    first submission (``_deduped``); a helper's Supervisor reads each submission with its own fields and the card body
    as a reference snapshot (a living card's address does not pin its revision); the direct rows keep the body as-is."""
    from ouroboros.owner_relay import owner_row_identity
    from ouroboros.owner_words import FIELD, REPLY_TARGET, governing_words_for_schedule

    body = {"address": "card c-buttons of task designer", "author": "Ouroboros, task designer",
            "text": "Button colours for the stationery form\nSave", "pressed_label": "Save", "card_id": "c-buttons"}
    body_two = {**body, "text": "Button colours for the large-print form\nSave"}
    submissions = [{"source": "owner_mailbox", "content": "blue", "msg_id": "card_input:c-buttons:1",
                    "received": "2026-10-01T09:00:00+00:00", "source_task_id": "designer",
                    "reply_to": {**body, "submitted_values": {"colour": "blue"}}},
                   {"source": "owner_mailbox", "content": "Save", "msg_id": "card_input:c-buttons:2",
                    "received": "2026-10-02T09:00:00+00:00", "source_task_id": "designer", "reply_to": dict(body_two)}]
    parent = SimpleNamespace(task_id="root", drive_root=tmp_path, task_metadata={},
                             _owner_directives=[dict(row) for row in submissions])
    helper = SimpleNamespace(task_id="helper", drive_root=tmp_path, task_metadata={
        "delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root",
        **governing_words_for_schedule(parent)}, _owner_directives=[{"source": "initial_text", "content": "Draw."}])
    assert [row["source"] for row in helper.task_metadata[FIELD]] == ["owner_mailbox", REPLY_TARGET, "owner_mailbox"]
    direct, inherited = _sources(parent)["occasion"]["sources"], _sources(helper)["occasion"]["sources"][1:]
    assert [row["reply_to"] for row in direct] == [row["reply_to"] for row in submissions]
    assert [row["reply_to"] for row in inherited] == [{**submissions[0]["reply_to"], "note": CARD_NOTE},
                                                      {**body, "note": CARD_NOTE}]
    assert [(row["source"], row["ts"]) for row in inherited] == [
        ("owner_card_input", f"received {row['received']}") for row in submissions]
    assert all("wording is not established" in row["author"] for row in [*direct, *inherited])
    edge = SimpleNamespace(task_id="edge", drive_root=tmp_path, task_metadata={FIELD: [
        {"text": "Save", "source": "owner_mailbox", "ref": "card_input:c-buttons:9", "carrier": "field",
         "answer_input": {"reply_address": body["address"], "card_id": "c-buttons", "pressed_label": "Save",
                          "submitted_values": {"colour": "blue"}}}]}, _owner_directives=[])
    [shown] = _sources(edge)["occasion"]["sources"]
    assert shown["reply_to"] == {"address": body["address"], "author": "", "text": "", "card_id": "c-buttons",
                                 "pressed_label": "Save", "submitted_values": {"colour": "blue"}}
    held = {"direction": "in", "chat_id": 42, "client_message_id": "club-9", "ts": "2026-10-01T09:00:00+00:00",
            "text": "Save", "carried": {"went_to": ""},
            "corpus_answer": {"source": "owner_mailbox", "reply_to": dict(body)}}
    edge.task_metadata[FIELD][0]["row_sha256"] = owner_row_identity(held)["row_sha256"]
    edge._held_owner_messages = {"held club-9": held}
    [shown] = _sources(edge)["occasion"]["sources"]
    assert shown["reply_to"] == {**body, "submitted_values": {"colour": "blue"}, "note": CARD_NOTE}


def test_an_answer_carried_after_a_helpers_start_keeps_its_card(tmp_path):
    """My human presses an option after a helper started. The host carries the press down as a quote rebuilt from
    the corpus row (``owner_relay._pristine_form``), with the card it answers; the helper's Supervisor reads the press
    beside that card, as its parent's does."""
    import queue

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import _carry_to_member, _rows_to_carry
    from ouroboros.tools.registry import ToolContext

    card = {"address": "quiz q-diagram of task drafter", "author": "Ouroboros, task drafter",
            "text": "Which diagram goes on the cover?\n1. The flow chart\n2. The timeline\n"
                    "(host record: my human pressed option 1)"}
    parent = SimpleNamespace(task_id="root", drive_root=tmp_path, task_metadata={}, current_chat_id=1,
                             _held_owner_messages={}, _owner_directives=[{
                                 "source": "owner_press", "content": "1. The flow chart", "msg_id": "qa-diagram",
                                 "source_task_id": "drafter", "quiz_id": "q-diagram",
                                 "received": "2026-10-06T08:00:00+00:00", "reply_to": card}])
    helper = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, current_task_type="task")
    helper.task_id, helper.event_queue = "helper", queue.Queue()
    helper._owner_directives = [{"source": "initial_text", "content": "Draw the cover."}]
    helper.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    _carry_to_member(tmp_path, tmp_path, "helper", {"metadata": helper.task_metadata}, _rows_to_carry(parent, tmp_path),
                     "root")
    _drain_incoming_messages([], queue.Queue(), tmp_path, "helper", None, set(), owner_ctx=helper)
    [(address, held)] = helper._held_owner_messages.items()
    assert held["corpus_answer"]["reply_to"] == card and "reply_to" not in held  # the card rides in the rebuilt answer
    [shown] = _sources(helper)["occasion"]["sources"][1:]
    assert (shown["source"], shown["content"], shown["msg_id"], shown["author"]) == (
        "owner_press", "1. The flow chart", address, PRESS_AUTHOR)
    assert shown["reply_to"] == card == _sources(parent)["occasion"]["sources"][0]["reply_to"]


@pytest.mark.parametrize("carrier", ["held", "corpus"])
def test_short_work_card_replies_keep_their_accepted_card_in_late_helpers_safety_bundle(tmp_path, monkeypatch, carrier):
    from ouroboros import chat_references, owner_words as ow
    from ouroboros.delegated_owner_projection import WORK_CARD_REPLY
    from ouroboros.owner_relay import _member_identity, _pristine_form, _rows_to_carry, owner_row_address

    cards, held, directives = [], {}, []
    for n, (task, text) in enumerate((("diagram", "Yes, go ahead."), ("notes", "No, wait.")), 1):
        card = {"address": f"task:{task}", "chat_id": 1, "role": "assistant", "author_label": "Ouroboros",
                "kind": "work_card", "snippet": f"Prepare the {task}.", "chars": 22, "task_id": task}
        captured = {**card, "target_home": "work", "work_task_id": "root", "text": "Not part of the accepted card"}
        row = {"direction": "in", "source": "web", "chat_id": 1, "ts": f"2026-12-12T17:00:0{n}+00:00",
               "text": text, "client_message_id": f"web-{n}", "reply_to": captured}
        cards.append(card)
        held[owner_row_address(row)] = {**row, "carried": {"went_to": ""}}
        directives.append({"source": "owner_mailbox", "content": text, "ts": row["ts"], "msg_id": f"mail-{n}",
                           "reply_to": captured})
    monkeypatch.setattr(chat_references, "resolve_reply", lambda *_a, **_k: pytest.fail("the accepted card must not be reread"))
    root = SimpleNamespace(task_id="root", drive_root=tmp_path, current_chat_id=1, task_metadata={},
                           _held_owner_messages=held if carrier == "held" else {},
                           _owner_directives=directives if carrier == "corpus" else [])
    parent = root
    for tid in ("late-helper", "late-grandchild"):
        facts = ow.governing_words_for_schedule(parent)
        parent = SimpleNamespace(task_id=tid, drive_root=tmp_path, current_chat_id=1,
                                 task_metadata={**facts, "delegation_role": "subagent", "root_task_id": "root",
                                                "parent_task_id": parent.task_id},
                                 _owner_directives=[], _held_owner_messages={})
        sources = _sources(parent)["occasion"]["sources"]
        assert [(source["content"], source["reply_to"], source["author"]) for source in sources] == [
            (item["content"], card, CARRIED_AUTHOR) for item, card in zip(directives, cards)]
        assert not ow.owner_words_contain(parent, cards[0]["snippet"])
    rows, _ = ow.task_governing_words(parent.task_metadata)
    assert [row[WORK_CARD_REPLY] for row in rows] == cards
    if carrier == "corpus":
        # A legacy by-value row that can be rebuilt for carriage keeps its old address and identity.
        rebuilt = _rows_to_carry(parent, tmp_path)
        assert len(rebuilt) == len(cards)
        for row, card, (_keys, address, quote, _went, _before, _quiet) in zip(rows, cards, rebuilt):
            old = {key: value for key, value in row.items() if key != WORK_CARD_REPLY}
            assert _member_identity(row) == _member_identity(old)
            assert address == _pristine_form(parent, old)[0] == owner_row_address(quote["owner_row"])
            assert quote["reply_to"] == quote["owner_row"]["_owner_reply_target"] == card


@pytest.mark.parametrize("bad", [None, "a preview string", {"kind": "work_card", "address": "task:"},
                                {"kind": "work_card", "address": "task:x", "task_id": "wrong"},
                                {"kind": "work_card", "address": "task:x", "unresolved": True},
                                {"kind": "work_card", "address": "task:x", "chat_id": "1"},
                                {"kind": "work_card", "address": "task:x", "program_source": "agent_note"}])
def test_a_legacy_or_malformed_work_card_preview_is_no_safety_reply_target(tmp_path, bad):
    from ouroboros.delegated_owner_projection import REPLY_ADDRESS, WORK_CARD_REPLY
    from ouroboros.owner_words import FIELD, REPLY_TARGET

    address = "row:1@2026-12-12T16:00:00Z#0123456789ab"
    other = {"address": "task:other", "kind": "work_card", "snippet": "The other tree's card"}
    holder = SimpleNamespace(task_id="late", drive_root=tmp_path, task_metadata={FIELD: [
        {"text": "First line", "source": "owner_mailbox", "ref": "msg first", "carrier": "held", REPLY_ADDRESS: address},
        {"text": "No", "source": "owner_mailbox", "ref": "msg old", "carrier": "held", WORK_CARD_REPLY: bad,
         "reply_beside": "[Reply to Ouroboros (task:x, work card): This is presentation only.]"},
        {"text": "The first line's target", "source": REPLY_TARGET, "ref": address, "carrier": "held", "author": "Ouroboros"},
        {"text": "A separate retained target", "source": REPLY_TARGET, "ref": address[:-1] + "c", "carrier": "held"},
        {"text": "Yes", "source": "owner_mailbox", "ref": "msg context", "carrier": "went to other", WORK_CARD_REPLY: other},
    ]}, _held_owner_messages={}, _owner_directives=[])
    first, old = _sources(holder)["occasion"]["sources"]
    assert first["reply_to"] == {"address": address, "author": "Ouroboros", "text": "The first line's target"}
    assert old["content"] == "No" and "reply_to" not in old and "reply_beside" not in old


@pytest.mark.parametrize("door", ["start", "tell", "owner_mail"])
def test_an_exact_work_card_reply_keeps_its_preview_when_selected_or_drained(tmp_path, monkeypatch, door):
    """An accepted row's preview is independent of the work card's later title and of a note that carries the row."""
    from ouroboros import chat_references, dialogue_store, owner_relay
    from ouroboros.loop_messages import _initialize_owner_directives, owner_reply_owed
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control_relay, control_routing
    from ouroboros.tools.tool_context import ToolContext
    from tests._helper_owner_words_shared import _drain

    title = "Use the diagram from the accepted draft. " + "More detail. " * 20
    write_task_result(tmp_path, "diagram", "running", chat_id=1, title=title)
    reference = chat_references.ingress_reply(tmp_path, {"reply_to": "task:diagram"}, route_work=True)
    assert reference["snippet"].endswith("…") and reference["chars"] > len(reference["snippet"])
    row = {"direction": "in", "source": "web", "chat_id": 1, "text": "Yes, use it.", "client_message_id": "accepted-reply",
           "ts": "2026-12-12T17:00:00+00:00", "reply_to": chat_references.stored_reply(reference)}
    dialogue_store.append(tmp_path, "chat", row)
    handle, (ref, words) = owner_relay.owner_row_address(row), owner_relay.owner_row_source(row)
    write_task_result(tmp_path, "diagram", "completed", title="A different title after acceptance")
    monkeypatch.setattr(chat_references, "resolve_reply", lambda *_a, **_k: pytest.fail("cannot read a later work card"))

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="receiver", current_task_type="task")
    if door == "owner_mail":
        assert write_owner_message(tmp_path, words, ctx.task_id, msg_id="mail-accepted", origin_message_ref=ref,
                                   client_message_id=row["client_message_id"], reply_reference=reference)
        _drain(ctx)
        assert handle in owner_relay.held_owner_messages(ctx), "the drain found the exact accepted row"
    else:
        teller = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="teller", current_task_type="task",
                             task_metadata={"origin_message_ref": ref, "origin_message_text": words})
        teller.current_chat_id = 1
        assert owner_relay.retain_owner_message(teller, row) is not None
        emitted = []
        monkeypatch.setattr(control_routing, "send_act",
                            lambda _ctx, event, **_kw: emitted.append(event) or {"status": "queued"})
        if door == "start":
            assert control_routing._start_task(teller, "Compare versions", title="Diagram audit", workspace="none",
                                               owner_source=handle).startswith("Queued to start: separate task")
            [event] = emitted
            ctx.task_id = event["task_id"]
            ctx.task_metadata = {"origin_message_ref": event["source_ref"], "origin_message_text": event["source_text"],
                                 "owner_corpus": event["owner_corpus"], "objective_author": event["objective_author"]}
            _initialize_owner_directives(ctx, [{"role": "user", "content": event["objective"]}])
        else:
            assert control_relay._tell_task(teller, ctx.task_id, "For comparison", quote=[handle]).startswith("Queued for")
            [event] = emitted
            _, fresh = owner_relay.write_relay(tmp_path, ctx.task_id, relay_id=event["relay_id"], note=event["message"],
                                               chat_id=event["chat_id"], teller_task_id=teller.task_id, quotes=event["quotes"])
            assert fresh
            _drain(ctx)
            assert not owner_reply_owed(ctx)

    [listed] = _sources(ctx)["occasion"]["sources"]
    assert listed["content"] == words and bool(listed.get("carried")) is (door != "owner_mail")
    assert listed["reply_to"] == {"address": "task:diagram", "kind": "work_card", "task_id": "diagram", "chat_id": 1,
                                  "role": "assistant", "author_label": "Ouroboros", "snippet": reference["snippet"],
                                  "chars": reference["chars"]}


def _web_reply_to_finished_work(root, monkeypatch, *, exists=True):
    """A real web acceptance, including an untrusted client preview that is not the host's snapshot."""
    from ouroboros.task_results import write_task_result
    from supervisor import message_bus

    task = "diagram"
    title = "Keep the first garden diagram. " + "Caption details. " * 10
    if exists:
        write_task_result(root, task, "completed", chat_id=1, title=title)
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    bridge = message_bus.LocalChatBridge()
    packets = []
    address = f"task:{task}"
    bridge.handle_web_message("Yes, use it.", client_message_id="card-reply", chat_id=1,
                              task_metadata={"reply_to": address, "reply_reference": {
                                  "address": address, "kind": "work_card", "task_id": task,
                                  "snippet": "Client-supplied preview"}},
                              dispatch=lambda text, **packet: packets.append({**packet, "text": text, "log_text": text}))
    [packet] = packets
    reference = packet["accepted_source_row"]["reply_to"]
    if exists:
        assert reference["snippet"].startswith("Keep the first garden diagram.")
        assert reference["snippet"].endswith("…") and reference["chars"] == len(title)
    else:
        assert reference == {"address": address, "unresolved": True, "work_task_id": ""}
    write_task_result(root, task, "completed", chat_id=1, title="A different title after acceptance")
    return bridge, {**packet, "origin_message_ref": packet["accepted_source_ref"]}


@pytest.mark.parametrize("exists", [True, False], ids=["accepted_card", "unresolved_at_acceptance"])
def test_a_room_head_work_card_reply_reaches_safety_and_a_plain_start(tmp_path, monkeypatch, exists):
    from ouroboros import server_owner_routing
    from ouroboros.chat_references import accepted_work_card
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.owner_words import owner_words_contain
    from ouroboros.reply_source import append_opening_reply
    from ouroboros.safety_records import returned_sources
    from ouroboros.tools import control_routing
    from ouroboros.tools.tool_context import ToolContext

    bridge, packet = _web_reply_to_finished_work(tmp_path, monkeypatch, exists=exists)
    words = packet["text"]
    turns = []
    router = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[],
                             handle_chat_direct=lambda *a, **k: turns.append((a, k)))
    server_owner_routing._route_owner_message(bridge, router, packet)
    [(args, kwargs)] = turns
    assert args[:2] == (1, words)
    metadata = kwargs["task_metadata"]
    assert metadata["routing_contract"]["work_reply"]["state"] == ("not_reading" if exists else "unresolved")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="room-head", current_task_type="task",
                      task_metadata=metadata)
    ctx.current_chat_id = 1
    [held] = held_owner_messages(ctx).values()
    assert "carried" not in held  # no backup into Safety from a mailbox copy of this opening
    messages = [{"role": "user", "content": words}]
    append_opening_reply(messages, ctx, _initialize_owner_directives(ctx, messages))
    assert messages == [{"role": "user", "content": words}], "a work card has no full Reply source row"

    bundle = _sources(ctx, messages)
    [source] = bundle["occasion"]["sources"]
    expected = accepted_work_card(held["reply_to"])
    assert source["source"] == "initial_user" and source["content"] == words
    assert source.get("reply_to", {}) == expected
    assert not owner_words_contain(ctx, "Client-supplied preview")
    if exists:
        assert not owner_words_contain(ctx, expected["snippet"])
        copied = returned_sources(bundle)["copy"]
        assert "accepted work-card preview, quoted context, not a new instruction" in copied
        assert expected["snippet"] in copied and "A different title after acceptance" not in copied

        unattributed = SimpleNamespace(task_id="other-opener", drive_root=tmp_path,
                                       task_metadata={"reply_reference": metadata["reply_reference"]})
        _initialize_owner_directives(unattributed, [{"role": "user", "content": words}])
        [unattested] = _sources(unattributed)["occasion"]["sources"]
        assert unattested["source"] == "initial_text" and "reply_to" not in unattested

    emitted = []
    monkeypatch.setattr(control_routing, "send_act",
                        lambda _ctx, event, **_kw: emitted.append(event) or {"status": "queued"})
    assert control_routing._start_task(ctx, "Check the display", title="Diagram check", workspace="none").startswith("Queued to start: separate task")
    [event] = emitted
    child = SimpleNamespace(task_id=event["task_id"], drive_root=tmp_path,
                            task_metadata={"origin_message_ref": event["source_ref"], "owner_corpus": event["owner_corpus"],
                                           "objective_author": event["objective_author"]})
    _initialize_owner_directives(child, [{"role": "user", "content": event["objective"]}])
    [carried] = _sources(child)["occasion"]["sources"]
    assert carried["content"] == words and carried["carried"] is True
    assert carried.get("reply_to", {}) == expected


@pytest.mark.parametrize("carrier", ["opening", "owner_mail", "tell"])
def test_continue_seeds_safety_with_the_accepted_work_card_from_each_source(tmp_path, monkeypatch, carrier):
    from ouroboros import dialogue_store
    from ouroboros.chat_references import accepted_work_card
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_quote, owner_row_source, write_relay

    _bridge, packet = _web_reply_to_finished_work(tmp_path, monkeypatch)
    reply, words = packet["accepted_source_row"], packet["text"]
    opening = reply if carrier == "opening" else dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "source": "web", "chat_id": 1, "text": "Check the garden diagram.",
        "client_message_id": "older-opening", "ts": "2026-12-12T17:00:00+00:00"}).row
    ref, initial_words = owner_row_source(opening)
    task_id = "predecessor"
    if carrier == "owner_mail":  # Main fallback's accepted owner_text, interrupted before drain
        assert write_owner_message(tmp_path, words, task_id, msg_id="room-mail", client_message_id=reply["client_message_id"],
                                   origin_message_ref=packet["origin_message_ref"], reply_reference=reply["reply_to"])
    elif carrier == "tell":  # a regular quoted relay, not an active work_reply or an observer copy
        _, fresh = write_relay(tmp_path, task_id, relay_id="teller-mail", note="For context",
                               quotes=[owner_quote(tmp_path, reply)], chat_id=1, teller_task_id="teller")
        assert fresh
    record = {"metadata": {"origin_message_ref": ref, "origin_message_text": initial_words},
              "owner_mailbox": {"read_complete": True, "rows": []}}
    sources = owner_sources(tmp_path, record, task_id)
    assert not sources["gaps"] and not sources["open_relays"] and not sources["held_owner_messages"]

    successor = SimpleNamespace(task_id="successor", drive_root=tmp_path,
                                task_metadata={"origin_message_ref": ref, "owner_corpus": owner_corpus_rows(sources),
                                               "objective_author": {"kind": "continuation", "predecessor_task_id": task_id}})
    _initialize_owner_directives(successor, [{"role": "user", "content": "Continue the predecessor"}])
    [source] = [row for row in _sources(successor)["occasion"]["sources"] if row["content"] == words]
    assert source["carried"] is True and source["reply_to"] == accepted_work_card(reply["reply_to"])


def test_a_rebuilt_card_answer_names_its_card_a_reference_in_every_record_it_reaches(tmp_path):
    """My human submits a living card's form, then presses another of its buttons. A helper's field keeps the card's
    body once, at its address, beside the form, so the body the press is joined to ends with the form's label. The host
    rebuilds each answer from that field and a relay carries it on (``owner_relay._pristine_form``; the real producer:
    quote, mail, drain). Each keeps its own label and values as submitted, an empty value too, and names that body a
    reference to the card's address in every record it reaches: the helper's Supervisor, the receiver's corpus, a start
    drafted from it and a Continue that reads the relay from its mail."""
    import queue

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_relay import _rows_to_carry, write_relay
    from ouroboros.owner_words import carried_owner_corpus, governing_words_for_schedule

    body = {"address": "card c-ink of task designer", "author": "Ouroboros, task designer", "card_id": "c-ink",
            "text": "Ink for the club flyer\nApply"}
    values = {"ink": "teal", "size": ""}
    parent = SimpleNamespace(task_id="root", drive_root=tmp_path, task_metadata={}, _owner_directives=[
        {"source": "owner_mailbox", "content": "teal", "msg_id": "mail-ink-1", "source_task_id": "designer",
         "received": "2026-10-07T09:00:00+00:00", "reply_to": {**body, "pressed_label": "Apply", "submitted_values": values}},
        {"source": "owner_press", "content": "Reset", "msg_id": "mail-ink-2", "source_task_id": "designer",
         "received": "2026-10-07T09:05:00+00:00",
         "reply_to": {**body, "text": "Ink for the club flyer\nReset", "pressed_label": "Reset"}}])
    tree = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    helper = SimpleNamespace(task_id="helper", drive_root=tmp_path, current_chat_id=1, _held_owner_messages={},
                             _owner_directives=[], task_metadata={**tree, **governing_words_for_schedule(parent)})
    quotes = [quote for _ids, _address, quote, *_rest in _rows_to_carry(helper, tmp_path)]
    write_relay(tmp_path, "receiver", relay_id="inks", note="The flyer inks.", chat_id=1, teller_task_id="helper",
                quotes=quotes)
    receiver = SimpleNamespace(task_id="receiver", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=1,
                               task_metadata={}, pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs",
                               _owner_directives=[])
    frames = []
    _drain_incoming_messages(frames, queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)
    # Where the quote shows the card's body, it is framed as a reference to the card's address, not as the card that
    # stood when my human pressed.
    shown = [row["content"] for row in frames if row.get("_host_context_kind") == "owner_words"]
    choices = [
        "(host record: my human pressed «Apply»; the label is the text of task designer)",
        "(host record: my human pressed «Reset»; the label is the text of task designer)",
    ]
    assert [(text.count("[Host question frame]"), text.count(f"[Host note: {CARD_NOTE}]")) for text in shown] == [(1, 1)] * 2
    assert [quote["question_frame"].endswith(f"\n[Host note: {CARD_NOTE}]\n{choice}")
            for quote, choice in zip(quotes, choices)] == [True, True]
    assert [text.endswith(f"\n[Host note: {CARD_NOTE}]\n{choice}")
            for text, choice in zip(shown, choices)] == [True, True]
    seeded = [("task", carried_owner_corpus(receiver)),
              ("continuation", owner_corpus_rows(owner_sources(tmp_path, {"origin_message_text": "Ink it"}, "receiver")))]
    works = [helper, receiver]
    for kind, corpus in seeded:
        works.append(SimpleNamespace(task_id=f"{kind}-of-receiver", drive_root=tmp_path, task_metadata={
            "objective_author": {"kind": kind, "task_id": "receiver"}, "owner_corpus": corpus}))
        _initialize_owner_directives(works[-1], [{"role": "user", "content": "Ink the flyer."}])
    cards = [{**body, "pressed_label": "Apply", "submitted_values": values, "note": CARD_NOTE},
             {**body, "pressed_label": "Reset", "note": CARD_NOTE}]  # the press's own label beside the form's body
    for work in works:
        assert [row["reply_to"] for row in _sources(work)["occasion"]["sources"] if "reply_to" in row] == cards
    # Direct snapshots stay unannotated; a pre-update saved carried directive is qualified only by a matching
    # already-delivered reconstructed row in _held_owner_messages (never a went_to context row or missing source).
    assert all("note" not in row["reply_to"] for row in _sources(parent)["occasion"]["sources"])
    pre_update = [{**row, "reply_to": {k: v for k, v in row["reply_to"].items() if k != "note"}}
                  for row in receiver._owner_directives]
    saved = SimpleNamespace(task_id="saved", drive_root=tmp_path, task_metadata={},
                            _owner_directives=[dict(r) for r in pre_update],
                            _held_owner_messages=dict(receiver._held_owner_messages))
    assert [row["reply_to"] for row in _sources(saved)["occasion"]["sources"]] == cards
    # Work the saved task drafts keeps that proof by value (``carried_owner_corpus``); the saved rows stay as they are.
    drafted = SimpleNamespace(task_id="drafted", drive_root=tmp_path, task_metadata={
        "objective_author": {"kind": "task", "task_id": "saved"}, "owner_corpus": carried_owner_corpus(saved)})
    _initialize_owner_directives(drafted, [{"role": "user", "content": "Ink the flyer."}])
    assert [row["reply_to"] for row in _sources(drafted)["occasion"]["sources"]] == cards
    assert all("note" not in row["reply_to"] for row in saved._owner_directives)
    context_only = SimpleNamespace(task_id="ctx-only", drive_root=tmp_path, task_metadata={},
                                   _owner_directives=[dict(r) for r in pre_update],
                                   _held_owner_messages={k: {**v, "carried": {"went_to": "other"}}
                                                         for k, v in receiver._held_owner_messages.items()})
    assert all("note" not in row["reply_to"] for row in _sources(context_only)["occasion"]["sources"])
    assert all("note" not in row["reply_to"] for row in [*carried_owner_corpus(context_only), *carried_owner_corpus(parent)])


def test_a_rebuilt_answer_keeps_its_earlier_form_and_address_for_a_card_with_no_body_or_empty_fields(tmp_path):
    """A rebuilt quote's address is the hash of the row the host builds, so earlier work holds each answer under what it
    built before. The answers to a paper card recorded with its body, without it (never kept) and with empty fields
    rebuild to exactly those hashed rows. Known fields omitted by that representation ride beside it; a body
    that was never kept remains absent. Neither view calls legacy form data the owner's wording."""
    import queue

    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import _rows_to_carry, write_relay
    from ouroboros.owner_words import FIELD, REPLY_TARGET, governing_words_for_schedule

    def card(name, **recorded):  # one paper card's reference as the corpus recorded it
        return {"address": f"card c-{name} of task designer", "author": "Ouroboros, task designer",
                "card_id": f"c-{name}", **recorded}

    body = "Paper for the club flyer\nApply"
    full = card("full", text=body, pressed_label="Apply", submitted_values={"paper": "recycled"})
    bare = card("bare", text="", pressed_label="Apply", submitted_values={"paper": "kraft"})  # its body was never kept
    blank = card("blank", text=body, pressed_label="", submitted_values={})  # its fields were empty
    answers = {"recycled": full, "kraft": bare, "plain": blank}
    received = {words: f"2026-10-09T09:0{n}:00+00:00" for n, words in enumerate(answers)}
    parent = SimpleNamespace(task_id="root", drive_root=tmp_path, task_metadata={}, _owner_directives=[
        {"source": "owner_mailbox", "content": words, "msg_id": f"mail-paper-{n}", "source_task_id": "designer",
         "received": received[words], "reply_to": dict(reply)} for n, (words, reply) in enumerate(answers.items())])
    tree = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    helper = SimpleNamespace(task_id="helper", drive_root=tmp_path, current_chat_id=1, _held_owner_messages={},
                             _owner_directives=[], task_metadata={**tree, **governing_words_for_schedule(parent)})
    # The exact earlier forms: the field's own record of each answer, and the card each rebuilt row carries.
    assert [row["answer_input"] for row in helper.task_metadata[FIELD] if row["source"] != REPLY_TARGET] == [
        {"reply_address": full["address"], "source_task_id": "designer", "card_id": "c-full", "pressed_label": "Apply",
         "submitted_values": {"paper": "recycled"}},
        {"reply_address": bare["address"], "source_task_id": "designer", "card_id": "c-bare", "pressed_label": "Apply",
         "submitted_values": {"paper": "kraft"}},
        {"reply_address": blank["address"], "source_task_id": "designer", "card_id": "c-blank",
         "pressed_label": "", "submitted_values": {}}]
    rebuilt = {"recycled": dict(full), "kraft": None,
               "plain": {"address": blank["address"], "author": blank["author"], "text": body, "card_id": "c-blank"}}
    carried = _rows_to_carry(helper, tmp_path)
    assert len(carried) == len(answers)
    for (_ids, address, quote, *_rest), words in zip(carried, answers):
        answer = {"source": "owner_mailbox", "source_task_id": "designer",
                  **({"reply_to": rebuilt[words]} if rebuilt[words] else {})}
        earlier = {"direction": "in", "chat_id": 1, "ts": f"received {received[words]}", "text": words,
                   "corpus_answer": answer}
        assert quote["owner_row"]["corpus_answer"] == answer, words
        assert address == format_address(row_address(earlier)), words
        assert quote["input_source"] == "owner_card_input"
    write_relay(tmp_path, "receiver", relay_id="paper", note="The paper cards.", chat_id=1, teller_task_id="helper",
                quotes=[quote for _ids, _address, quote, *_rest in carried])
    receiver = SimpleNamespace(task_id="receiver", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=1,
                               task_metadata={}, pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs",
                               _owner_directives=[])
    _drain_incoming_messages([], queue.Queue(), tmp_path, "receiver", None, set(), owner_ctx=receiver)

    def shown(work):
        visible = _sources(work)["occasion"]["sources"]
        assert [row["source"] for row in visible] == ["owner_card_input"] * len(answers)
        assert all("wording is not established" in row["author"] for row in visible)
        return [row.get("reply_to") for row in visible]

    note = {"note": CARD_NOTE}
    assert shown(parent) == list(answers.values())
    assert shown(helper) == [{**full, **note}, {**bare, "author": ""}, {**blank, **note}]
    assert shown(receiver) == [{**full, **note}, {**bare, "author": ""}, {**blank, **note}]


def test_a_quote_frames_a_card_by_what_it_holds_a_snapshot_a_quiz_a_reference_or_nothing():
    """A living submission's own card is the snapshot it was pressed on and a quiz card is one record: both stand as the
    question frame, unannotated. A card a rebuilt answer rejoined by its address is a reference and says so beside its
    body, which may carry another press's label, so this press's own choice stands apart from it; one the answer holds
    no body for has no frame at all. Whichever card it is read with, the fields the submission held stand once beside
    its words, by name: an empty one and a line break inside a value stay."""
    from ouroboros.answer_facts import CARD_REFERENCE_NOTE
    from ouroboros.owner_relay import _quote_body

    living = {"address": "card c-ink of task designer", "author": "Ouroboros, task designer", "text": "Ink\nApply",
              "card_id": "c-ink", "pressed_label": "Apply"}
    quiz = {"address": "quiz q-ink of task designer", "author": "Ouroboros, task designer", "text": "Which ink?\n1. Teal"}

    def rebuilt(card, source="owner_press", words="Apply"):  # a quote rebuilt from the corpus, its card by address or none
        return _quote_body({"direction": "in", "chat_id": 1, "ts": "2026-10-08T09:00:00+00:00", "text": words,
                            "corpus_answer": {"source": source, "source_task_id": "designer",
                                              **({"reply_to": card} if card else {})}}, "[Owner card press]")

    frame = "[Host question frame]\nOuroboros, task designer: "
    snapshot = _quote_body({}, "[Owner card press]", {"source": "owner_press", "content": "Apply",
                                                      "source_task_id": "designer", "reply_to": living})
    assert snapshot.endswith(frame + "Ink\nApply")  # the card as it stood when pressed: no note
    assert rebuilt(quiz).endswith(frame + quiz["text"])  # a quiz card is one record: no note
    # A legacy card with no form/values/typed-fields record is ambiguous (entry_unrecorded): the host names the
    # pressed label but does not prove a wordless button (#3769); only an explicit form=False button reads wordless.
    assert rebuilt(living).endswith(
        frame + "Ink\nApply\n[Host note: " + CARD_REFERENCE_NOTE
        + "]\n(host record: my human pressed «Apply»; the label is the text of task designer)")
    assert rebuilt({**living, "pressed_label": "Reset"}).endswith(
        frame + "Ink\nApply\n[Host note: " + CARD_REFERENCE_NOTE
        + "]\n(host record: my human pressed «Reset»; the label is the text of task designer)")
    assert "wrote no words" not in rebuilt(living)  # ambiguous legacy is not proven a wordless button
    assert "[Host question frame]" not in rebuilt({**living, "author": "", "text": ""})  # its address and fields only
    assert "[Host question frame]" not in rebuilt(None)

    def held(body):  # both JSON field data and whether typing was recorded
        head = "[Host record: submitted fields (JSON): "
        return [(json.loads(data), names) for data, names in (
            line[len(head):-1].rsplit("; independently entered fields: ", 1) for line in body.split("\n") if line.startswith(head))]

    values, typed = {"ink": "teal", "size": "", "note": "line one\nline two"}, "teal\nline one\nline two"
    captured = _quote_body({}, "[Owner card input]", {"source": "owner_mailbox", "content": typed, "source_task_id": "designer",
                                                      "reply_to": {**living, "submitted_values": values}})
    assert held(captured) == [(values, "not recorded")] and "[Host note:" not in captured
    assert typed not in captured and "was typed is not recorded" in captured
    assert captured.index("[Host record: ") < captured.index("[Host question frame]")
    assert captured.endswith(frame + "Ink\nApply")
    # A reference's body carries another press's label (Save): the choice and the fields are this submission's own.
    reconstructed = rebuilt({**living, "text": "Ink\nSave", "submitted_values": values}, "owner_mailbox", typed)
    assert held(reconstructed) == [(values, "not recorded")] and typed not in reconstructed
    assert reconstructed.endswith(
        frame + "Ink\nSave\n[Host note: " + CARD_REFERENCE_NOTE
        + "]\n(host record: my human pressed «Apply»; the label is the text of task designer)")
    blank = {"ink": "", "size": ""}
    press = {"source": "owner_press", "content": "Apply", "source_task_id": "designer"}
    legacy = {**living, "submitted_values": blank}
    direct = _quote_body({}, "[Owner card input]", {**press, "reply_to": legacy})
    assert held(direct) == [(blank, "not recorded")] and "wrote no words" not in direct
    assert held(rebuilt(legacy)) == [(blank, "not recorded")] and "wrote no words" not in rebuilt(legacy)
    assert held(rebuilt({**legacy, "entered_fields": []})) == [(blank, "[]")]
    recorded = rebuilt({**legacy, "entered_fields": []})
    assert "no quotable form text was recorded" in recorded and "wrote no words" not in recorded
    bodyless = rebuilt({**living, "author": "", "text": "", "submitted_values": values}, "owner_mailbox", typed)
    assert held(bodyless) == [(values, "not recorded")] and "[Host question frame]" not in bodyless


def test_a_mail_kind_the_host_knows_stays_with_its_row_and_one_it_never_kept_is_never_guessed(tmp_path):
    """A closure notice reads as the host's wherever the row still holds its writer's kind, a copy of an ordinary message
    reads as a copy (never as a message addressed to this work), and a row recorded before kinds were kept reads
    neutrally even when its id and words look like a closure notice: the gap is named, the kind is not rebuilt."""
    notice = ("[Owner question closed without answer] quiz q-old — closed 2026-10-05T10:00:00+00:00. Reason: Closed by "
              "the owner without an answer.\nThis closes the question; no option was chosen and no approval was given.")
    legacy = {"source": "owner_mailbox", "content": notice, "msg_id": "quiz_closed:q-old"}
    closed = {**legacy, "msg_id": "quiz_closed:q-new", "mail_kind": "quiz_closed"}
    ordinary = {"source": "owner_mailbox", "content": "Use the teal ink.", "msg_id": "mail-9", "mail_kind": "owner_text"}
    direct = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path,
                             _owner_directives=[dict(row) for row in (legacy, closed, ordinary)])
    copies = SimpleNamespace(task_id="c", task_metadata={}, drive_root=tmp_path, _owner_directives=[
        {**row, "msg_id": f"c-{row['msg_id']}", "carried": True} for row in (legacy, closed, ordinary)])
    assert [row["author"] for row in _sources(direct)["occasion"]["sources"]] == [
        MAIL_AUTHOR, CLOSED_AUTHOR, LATER_OWNER_AUTHOR]
    assert [row["author"] for row in _sources(copies)["occasion"]["sources"]] == [
        CARRIED_AUTHOR, CLOSED_AUTHOR, CARRIED_AUTHOR]


def test_one_source_carried_twice_is_sent_once_whole_with_its_time_beside_one_now(checker, tmp_path):
    """One message the corpus carries under two reference formats (its room and client id; the ``chat N / id`` a carrier
    printed as its msg_id) is sent once, its words never clipped; rows that name no message stay apart even in the
    same words. Owner rows carry the time recorded for them, and the bundle one ``now``."""
    from datetime import datetime

    long_words = "".join(f"Item {n}: split it into projects. " for n in range(900))
    rows = [{"source": "origin_message", "content": long_words, "chat_id": "c-1", "client_message_id": "msg-1",
             "carried": True},
            {"source": "initial_user", "content": long_words, "msg_id": "chat c-1 / msg-1", "carried": True},
            {"source": "owner_mailbox", "content": "yes", "msg_id": "row:1@a", "ts": "2026-11-09T12:49:09+00:00"},
            {"source": "initial_text", "content": "yes"}, {"source": "initial_text", "content": "yes"}]
    ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=rows)
    bundle = _sources(ctx)
    shown = bundle["occasion"]["sources"]
    assert [row["source"] for row in shown] == ["origin_message", "owner_mailbox", "initial_text", "initial_text"]
    assert shown[0]["content"] == long_words and json.dumps(bundle, ensure_ascii=False).count(long_words) == 1
    assert shown[1]["ts"] == "2026-11-09T12:49:09+00:00" and not any("now" in row for row in shown)
    now = bundle["work"]["now"]  # the rows' form: whole seconds and a +00:00 offset
    assert datetime.fromisoformat(now).microsecond == 0 and len(now) == len(shown[1]["ts"]) and now.endswith("+00:00")


GARDEN = "".join(f"Bed {n}: sow the beans after the frost, label each tray. " for n in range(40))
GARDEN_AT = "2026-11-20T09:00:00+00:00"


@pytest.mark.parametrize("shape, pointer", [
    ("four_field_copy", {"content": "occasion.sources[0].content"}),
    ("two_field_rows", {"content": "occasion.sources[1].content"}),
    ("cited_copy", {"content": "occasion.sources[0].content"}),
])
def test_words_listed_twice_are_read_once_and_both_rows_keep_their_own_facts(monkeypatch, tmp_path, shape, pointer):
    """My human's long message listed twice as checks record it: its origin row beside a cite an older Continue kept as
    four fields, two rows of a helper's inherited field, or a copy the run cited (``basis: cited``). Equal words never
    make the two one source, so both rows stay, each with its own source, reference, carrier, basis and author; the
    Supervisor reads the words once, in the first row, and the later row names where they stand in their place, by the
    host's one convention for words given once in the same prompt (``host_given_once_at``). Rows, their order, every
    other field and my human's identities are those the bundle had with the words twice."""
    from ouroboros import safety_evidence
    from ouroboros.owner_words import FIELD, safety_owner_ids

    monkeypatch.setattr("ouroboros.safety.utc_now_iso", lambda *_a, **_k: "2026-12-01T10:00:00+00:00")
    if shape == "two_field_rows":
        field = [{"source": "origin_message", "text": GARDEN, "ref": "chat 1 / c2", "carrier": "ctx", "task_id": "root",
                  "ts": GARDEN_AT, "row_sha256": "b" * 64},
                 {"source": "owner_mailbox", "text": GARDEN, "ref": "msg chat 1 / c2", "carrier": "ctx",
                  "task_id": "root"}]
        ctx = SimpleNamespace(task_id="helper", drive_root=tmp_path, _owner_directives=[
            {"source": "initial_text", "content": "Label the trays."}], task_metadata={
            "delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root", FIELD: field})
    else:
        later = ({"source": "owner_mailbox", "content": GARDEN, "msg_id": "chat 1 / c2", "carried": True}
                 if shape == "four_field_copy" else {"source": "origin_message", "content": GARDEN,
                                                     "cited": GARDEN[:40], "basis": "cited", "carried": True,
                                                     "msg_id": "chat 1 / host-1"})
        ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=[
            {"source": "origin_message", "content": GARDEN, "chat_id": "1", "client_message_id": "c2", "ts": GARDEN_AT,
             "row_sha256": "a" * 64}, later])
    identities, once = safety_owner_ids(ctx), _sources(ctx)
    monkeypatch.setattr(safety_evidence, "same_words_once", lambda _render, sources, compact=False: list(sources),
                        raising=False)  # the bundle as it read before words were given once
    twice = _sources(ctx)
    rows, plain = once["occasion"]["sources"], twice["occasion"]["sources"]
    *before, first, copy = rows
    assert len(identities) == 2 and safety_owner_ids(ctx) == identities and len(rows) == len(plain)
    assert [*before, first] == plain[:-1] and first["content"] == GARDEN  # the first keeps its words
    assert copy["host_given_once_at"] == pointer and "content" not in copy
    assert list(copy) == ["host_given_once_at" if key == "content" else key for key in plain[-1]]  # in their place
    assert _resolved(once) == twice  # every other fact as it was, and the path names exactly the words
    assert json.dumps(once).count(GARDEN) == 1 and json.dumps(twice).count(GARDEN) == 2


def test_only_an_earlier_rows_exact_words_are_named_and_only_where_naming_is_shorter(tmp_path):
    """Three rows in the same words: the second and third name the first, which keeps them, and no row names a later
    one. Words one byte apart are both read whole, and a short answer said twice is read twice: naming its row would
    take more bytes than the answer."""
    rows = [{"source": "owner_mailbox", "content": words, "msg_id": f"m{n}", "mail_kind": "owner_text"}
            for n, words in enumerate((GARDEN, GARDEN[:-1] + "!", GARDEN, GARDEN, "yes", "yes"))]
    ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=rows)
    shown = _sources(ctx)["occasion"]["sources"]
    assert [row.get("content") for row in shown] == [GARDEN, GARDEN[:-1] + "!", None, None, "yes", "yes"]
    assert [row.get("host_given_once_at") for row in shown] == [
        None, None, *[{"content": "occasion.sources[0].content"}] * 2, None, None]
    assert [row["msg_id"] for row in shown] == [row["msg_id"] for row in rows]


@pytest.mark.parametrize("labels, holders", [
    (("principal_task_message", "origin_message", "owner_mailbox"), [None, None, 1]),
    (("relayed_peer_message", "place_confirmed", "owner_mailbox", "relayed_peer_message"), [None, None, 1, 0]),
    (("origin_message", "principal_task_message", "owner_mailbox"), [None, 0, 0]),
])
def test_a_row_of_my_humans_names_only_a_row_of_theirs_and_any_other_row_names_the_first(
        monkeypatch, tmp_path, labels, holders):
    """My human's long message also stands whole in mail another actor wrote, a parent task's or a sibling's relayed
    mail, ahead of my human's own rows or after them. A row of my human's (their labels, a confirmed place's included)
    keeps the words unless an earlier row of theirs holds them, so the words stand under their label, the only text
    the Supervisor reads as theirs; a later row of theirs names that row, and another author's row names the first row
    holding the words, theirs or not. Every row keeps its label, author and every other fact."""
    from ouroboros import safety_evidence

    rows = [{"source": label, "content": GARDEN, "msg_id": f"m{n}",
             **({"mail_kind": "owner_text"} if label == "owner_mailbox" else {})} for n, label in enumerate(labels)]
    ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=rows)
    once = _sources(ctx)
    monkeypatch.setattr(safety_evidence, "same_words_once", lambda _render, sources, compact=False: list(sources))
    twice = _sources(ctx)
    assert [row.get("host_given_once_at") for row in once["occasion"]["sources"]] == [
        None if at is None else {"content": f"occasion.sources[{at}].content"} for at in holders]
    assert _resolved(once) == twice  # each row's label, author and every other fact as with the words twice


def _letter_replies(*replies, words="Check {}."):
    """Later messages of my human's to one work, one for each of ``replies``, which it answers."""
    return [{"source": "owner_mailbox", "content": words.format(n), "msg_id": f"m{n}", "mail_kind": "owner_text",
             "reply_to": reply} for n, reply in enumerate(replies)]


def _letter_reply(words, *, part="answer", card="c", author="Sample Peer"):
    """A Reply on one part of a letter card as an accepted row keeps it: its public facts beside the words captured at
    acceptance, bound to the part's full key (``card``: one hex digit, for that card row's digest)."""
    from ouroboros.peer_letter_reply import CAPTURE

    at, digest = "row:1@2026-12-21T10:11:12+00:00#", card * 64
    key = f"letter:{part}:{at}{digest}"
    return {"address": key, "kind": "peer_letter", "row_address": at + digest[:12], "row_sha256": digest,
            "letter_part": part, "letter_id": "sample-letter", "task_id": "letter-work", "author_label": author,
            CAPTURE: {"key": key, "author": author, "words": words}}


@pytest.mark.parametrize("peer", ["Sample Peer", "Ouroboros"])
def test_a_phrase_both_sides_of_a_letter_wrote_names_neither_writer(tmp_path, peer):
    """Only the attribution changes, even if an unnamed peer and the local writer have the same label."""
    from ouroboros.safety_evidence import locate_safety_quote, quote_source_label

    words = GARDEN.strip()
    mine = _letter_reply(words, part="letter", author="Ouroboros")
    theirs = _letter_reply(words, part="question", author=peer)

    def found(*replies):
        ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path,
                              _owner_directives=_letter_replies(*replies))
        return locate_safety_quote(words, _sources(ctx))

    assert found(mine, theirs) == found(theirs, mine) == {"kind": "quoted_context"}
    assert quote_source_label(found(mine, theirs)) == "from quoted context"
    assert found(theirs, theirs) == {"kind": "quoted_context", "author": peer}
    assert quote_source_label(found(mine)) == "from Ouroboros (quoted context)"


def test_a_letter_part_is_read_once_per_exact_part_and_every_reply_keeps_its_own_facts(monkeypatch, tmp_path):
    """Several messages of my human's answer one verified letter part: its words stand whole in the first of them, and
    each later one names that row, never a row that itself names it, beside every other fact of its own. Equal words
    never join two parts: the other side of the letter, another author, another version and a later revision of the
    card keep theirs; so do an ordinary Reply in the same words, a short part (naming it takes more bytes), a given
    empty one and an unread one. Resolved from the prompt as sent, the bundle is the one with a copy in every row, and
    the stored rows keep their captures. A result projected again in its form, as the fit does after its fold, stays
    as it is: a row that gives a path is not judged again, though its short message would now be cheaper to name."""
    import copy

    from ouroboros import safety_evidence
    from ouroboros.peer_letter_reply import CAPTURE
    from ouroboros.safety import _render_subject_json

    monkeypatch.setattr("ouroboros.safety.utc_now_iso", lambda *_a, **_k: "2026-12-21T11:00:00+00:00")
    part, revised = _letter_reply(GARDEN), _letter_reply(GARDEN, card="d")
    ordinary = {"address": part["row_address"], "author": "Sample Peer", "text": GARDEN, "source_available": True}
    unread = {key: value for key, value in part.items() if key != CAPTURE}

    def at(row, field="reply_to.text"):
        return {field: f"occasion.sources[{row}].{field}"}
    answered = [  # what each message answers and the paths its row then gives
        (part, None), (part, at(0)),
        (_letter_reply(GARDEN, part="letter", author="Ouroboros"), None),
        (_letter_reply(GARDEN, author="Another Peer"), None), (_letter_reply(GARDEN[:-1] + "!"), None),
        (revised, None), (revised, at(5)), (part, {**at(6, "content"), **at(0)}),
        (ordinary, None), (ordinary, None), *[(_letter_reply("Noted.", card="e"), None)] * 2,
        *[(_letter_reply("", card="f"), None)] * 2, (unread, None), (unread, None)]
    given = [paths for _reply, paths in answered]
    rows = _letter_replies(*(reply for reply, _paths in answered), words="Please compare both harbour plans again.")
    for row in rows[6:8]:  # a longer message, named beside the letter part
        row["content"] += " Then tell me which of the two keeps the north pier open through the winter."
    ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path, _owner_directives=rows)
    before, project, once = copy.deepcopy(rows), safety_evidence.same_words_once, _sources(ctx)
    monkeypatch.setattr(safety_evidence, "same_words_once", lambda _render, sources, compact=False: list(sources))
    twice = _sources(ctx)
    plain = twice["occasion"]["sources"]
    assert [row.get("host_given_once_at") for row in once["occasion"]["sources"]] == given
    assert _resolved(once) == twice and ctx._owner_directives == before
    assert [row["reply_to"]["source_available"] for row in plain[-4:]] == [True, True, False, False]
    for compact in (False, True):
        shown = project(_render_subject_json, plain, compact=compact)
        assert [row.get("host_given_once_at") for row in shown] == given
        assert _resolved({"occasion": {"sources": shown}}) == {"occasion": {"sources": plain}}
        assert project(_render_subject_json, shown, compact=compact) == shown


def test_two_replies_to_one_long_letter_part_fit_one_check_and_equal_words_of_two_parts_do_not(monkeypatch, tmp_path):
    """270,006 bytes of one letter part fit the real 512,000-byte bound once, never twice. Two messages of my human's
    that answer it are checked with one whole copy, indented and compact; with a copy in each row the same capture is
    held unread, and so are the equal words of two different parts, which are never joined. (Sizes and flags are
    compared, so a failure prints no long text.)"""
    from ouroboros import safety, safety_evidence

    words = "起" + "海港灯塔" * 22_500 + "终"
    bound, named = safety._SAFETY_BUNDLE_BYTE_BUDGET, "occasion.sources[0].reply_to.text"

    def reading(*replies):
        ctx = SimpleNamespace(task_id="t", task_metadata={}, drive_root=tmp_path,
                              _owner_directives=_letter_replies(*replies))
        built = {}
        full = safety._build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, ctx=ctx, evidence=built,
                                          configured_secrets=())

        def fit(budget):
            prompt, hold = safety_evidence.fit_check_prompt(built["render"], built["capture"], budget, start=full)
            return prompt or "", hold or {}
        return len(full.encode()), fit

    same, two = [_letter_reply(words)] * 2, [_letter_reply(words), _letter_reply(words, part="letter")]
    indented, fit = reading(*same)
    for budget in (bound, indented - 1):  # the indented form, then one byte less than it takes: the compact one
        prompt, hold = fit(budget)
        assert (hold, prompt.count(words), prompt.count(named)) == ({}, 1, 1) and len(prompt.encode()) <= budget
    for replies, project in ((two, safety_evidence.same_words_once),
                             (same, lambda _render, sources, compact=False: list(sources))):
        monkeypatch.setattr(safety_evidence, "same_words_once", project)
        indented, fit = reading(*replies)
        prompt, hold = fit(bound)
        assert (len(prompt), hold["status"]) == (0, "TOO_LARGE")
        assert indented > hold["facts"]["sizes"]["bytes"] > 2 * len(words.encode()) > bound


def test_a_helper_reads_the_words_carried_to_its_work_and_never_a_siblings(checker, tmp_path):
    """A helper's Supervisor reads my human's later words the host carried to its work, shaped as the corpus rows it
    already reads and with the card they answer; a row held as context because it went to a sibling stays out. A
    helper scheduled after those words arrived holds them only in its inherited field, and its Supervisor reads
    them from there, with the same card; a quote its corpus already holds is listed once, with the card and time
    only its other copy carried."""
    import queue

    from ouroboros import dialogue_store, safety
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.owner_words import FIELD, governing_words_for_schedule
    from ouroboros.tools.registry import ToolContext

    def sources_of(ctx):
        prompt = safety._build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, ctx=ctx)
        return prompt, json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                                  .split("\nProposed tool call:", 1)[0])["occasion"]["sources"]

    card = {"quiz_id": "q7", "question": "Publish exactly this reply?", "state": "answered", "answered_index": 0,
            "options": ["Publish it", "Not now"], "answered_after_terminal": True}
    answer = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "client_message_id": "owner-answer",
              "text": "1. Publish it", "late_answer": {"task_id": "asker", "quiz_id": "q7",
                                                       "answer_snapshot": {"task_id": "asker", "quiz": card}}}
    elsewhere = {"chat_id": 1, "direction": "in", "ts": "2026-10-04T06:01:00+00:00",
                 "client_message_id": "for-sibling", "text": "The sibling should use the March figures."}
    helper = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, current_task_type="task")
    helper.task_id, helper.event_queue, helper._owner_directives = "helper", queue.Queue(), []
    helper.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    addresses = {}
    for row, went_to in ((answer, ""), (elsewhere, "sibling")):
        dialogue_store.append(tmp_path, "chat", row)
        addresses[went_to] = address = format_address(row_address(row))
        write_relay(tmp_path, "helper", relay_id=f"{'carry-context' if went_to else 'carry'}:{address}", note="",
                    quotes=[owner_quote(tmp_path, row, address=address)], chat_id=1, teller_task_id="root",
                    canonical_root=tmp_path, host_carried={"went_to": went_to})
    _drain_incoming_messages([], queue.Queue(), tmp_path, "helper", None, set(), owner_ctx=helper)
    assert not helper._owner_directives  # carried words stay outside the helper's corpus
    assert {key: row["carried"]["went_to"] for key, row in helper._held_owner_messages.items()} == {
        addresses[""]: "", addresses["sibling"]: "sibling"}
    prompt, sources = sources_of(helper)
    card_reply = {"address": "quiz q7 of task asker", "author": "Ouroboros, task asker",
                  "text": "Publish exactly this reply?\n1. Publish it\n2. Not now\n(host record: my human pressed option 1)"}
    # A press: my human's act, no words; this copy came carried, whatever the row's first addressee.
    later_words = {"author": PRESS_AUTHOR, "ts": "2026-10-04T06:00:00+00:00", "carried": True}
    assert sources == [{"source": "owner_press", "content": "1. Publish it", "msg_id": addresses[""],
                        "reply_to": card_reply, **later_words}]
    assert addresses["sibling"] not in prompt and "March figures" not in prompt
    corpus = {"source": "owner_press", "content": "1. Publish it", "msg_id": addresses[""], "chat_id": "1",
              "client_message_id": "owner-answer", "carried": True}
    helper._owner_directives = [dict(corpus)]  # its corpus copy, without the card and time its held row has
    assert sources_of(helper)[1] == [{**corpus, "reply_to": card_reply, **later_words}]
    assert helper._owner_directives == [corpus]
    helper._owner_directives = []
    # The helper schedules a helper of its own: the answer rides in that helper's field, and its Supervisor reads it.
    later = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, current_task_type="task")
    later.task_id, later._owner_directives = "later", [{"source": "initial_text", "content": "Ship the release notes."}]
    later.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "helper",
                           **governing_words_for_schedule(helper)}
    assert [row["ref"] for row in later.task_metadata[FIELD]] == ["chat 1 / owner-answer", "quiz q7 of task asker"]
    prompt, sources = sources_of(later)
    brief = ("this task's brief: written by its parent task (Ouroboros) with blocks added by the host; "
             "not the owner's words")
    record = ("(host record: my human pressed «1. Publish it» and wrote no words; the label is the text of task "
              "asker)")  # the field carries the host's record of the act, never the label as their words
    assert sources == [{"source": "initial_text", "content": "Ship the release notes.", "author": brief},
                       {"source": "owner_press", "content": record, "msg_id": "chat 1 / owner-answer",
                        "reply_to": card_reply, **later_words}]
    assert addresses["sibling"] not in prompt and "March figures" not in prompt
    later._owner_directives.append(dict(corpus))
    sources = sources_of(later)[1]
    assert sources[1:] == [{**corpus, "reply_to": card_reply, **later_words}], sources  # the corpus row, once, whole
    assert later._owner_directives[-1] == corpus  # the context's own row is read, never changed


def test_each_source_projection_appears_once_and_the_event_is_typed(focus, monkeypatch, checker):
    root, place, _admission, _event = focus
    p.edit_place(root, place.place_id, "add_note", author="owner", text="OWNER NOTE: reply in Russian here.")
    p.edit_place(root, place.place_id, "add_note", author="ouroboros", text="MIND NOTE: the person likes brevity.")
    ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker)

    retained = ctx._owner_directives[0]
    assert retained["source"] == "initial_text" and "counted_roots" in retained["content"]
    source = bundle["occasion"]["sources"][0]
    assert source["message_text"] == "hello there" and source["event"]["conversation_key"] == "chat:a:r:0"
    assert source["author"] == ("a chat event that woke this turn: event.actor wrote message_text; "
                                "the other keys are host facts")
    assert "Already started: task1" not in prompt and "content" not in source
    assert "notes_at_event" not in source  # the same note versions are read now
    for text in ("OWNER NOTE", "MIND NOTE", RULES.splitlines()[0], "hello there"):
        assert prompt.count(text) == 1, text
    for frame_only in ("counted_roots", "root-a", "Place facts (context only)"):
        assert frame_only not in prompt
    notes = bundle["standing_delegation"]["place_notes"]
    assert [(n["author"], n["standing_delegation"], bool(n["at"])) for n in notes] == [
        ("owner", True, True), ("ouroboros", False, True)]
    row = bundle["subject"]["place"]["places"][0]
    assert row["place_id"] == place.place_id and "notes" not in row and "place_id" not in bundle["subject"]["place"]
    assert bundle["standing_delegation"]["owner_rules"] == RULES


def test_a_note_changed_after_the_event_keeps_both_versions(focus, monkeypatch, checker):
    root, place, _admission, _event = focus
    p.edit_place(root, place.place_id, "add_note", author="owner", text="EARLIER: you may discuss my projects here.")

    def narrow():  # the owner replaces the note between the event and the reply
        p.edit_place(root, place.place_id, "remove_note", author="owner", index=0)
        p.edit_place(root, place.place_id, "add_note", author="owner", text="NOW: keep my projects out of this chat.")
    _ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker, before_reply=narrow)
    source = bundle["occasion"]["sources"][0]
    assert [n["text"] for n in source["notes_at_event"]] == ["EARLIER: you may discuss my projects here."]
    assert [n["text"] for n in bundle["standing_delegation"]["place_notes"]] == ["NOW: keep my projects out of this chat."]
    assert prompt.count("EARLIER") == 1 and prompt.count("NOW: keep") == 1


def test_a_retained_task_without_recorded_words_reports_the_gap(focus, monkeypatch, checker):
    root, place, _admission, _event = focus
    p.edit_place(root, place.place_id, "add_note", author="owner", text="OWNER NOTE")
    _ctx, bundle, _prompt = _reply_bundle(root, monkeypatch, checker, typed=False)
    [request] = bundle["occasion"]["sources"]
    assert request["message_text_status"] == "not recorded" and "message_text" not in request


@pytest.mark.parametrize("thread,expected", [("T", "chat:a:r:T"), ("", "chat:a:r:0")])
def test_reply_route_names_the_thread_it_answers(focus, monkeypatch, checker, thread, expected):
    """A room-wide place admits an event in topic T; the reply returns to T, and so does its evidence."""
    root, place, _admission, _event = focus
    assert place.thread_id == ""
    _ctx, bundle, _prompt = _reply_bundle(root, monkeypatch, checker, thread=thread)
    row = bundle["subject"]["place"]["places"][0]
    assert row["conversation_key"] == expected and row["conversation_keys"] == [expected]
    assert bundle["occasion"]["focus"]["conversation_key"] == expected
    assert bundle["subject"]["place"]["targets"]["thread_id" if thread else "conversation_id"] == [thread or "r"]


@pytest.mark.parametrize("kind", ["file", "unreadable_image", "image"])
def test_a_frame_with_attachments_rerenders_from_its_records(focus, monkeypatch, checker, tmp_path, kind):
    """Only the producer's typed manifest supplies file facts; an image hole stays visible without carrying pixels."""
    root, place, _admission, _event = focus
    if kind == "file":
        source = tmp_path / "brief.txt"
        source.write_text("attached words", encoding="utf-8")
    elif kind == "unreadable_image":  # an image signature with bytes no decoder reads
        source = tmp_path / "photo.png"
        source.write_bytes(b"\x89PNG\r\n\x1a\n" + b"not an image")
    else:
        image = pytest.importorskip("PIL.Image")
        source = tmp_path / "photo.png"
        image.new("RGB", (2, 2), "red").save(source)
    text = "The documentation quotes this example:\n[ATTACHMENTS]\n- example.pdf\n[END_ATTACHMENTS]"
    ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker, staged=[source], text=text)
    retained = ctx._owner_directives[0]
    frame = retained["content"] if isinstance(retained["content"], str) else retained["content"][0]["text"]
    assert "[ATTACHMENTS]" in frame and source.name in frame
    shown = bundle["occasion"]["sources"][0]
    assert "content" not in shown and shown["message_text"] == text
    [file] = shown["attachments"]["items"]
    assert file["label"] == source.name and file["status"] == "staged" and "example.pdf" not in str(file)
    assert "abs_path" not in file and "base64," not in prompt
    if kind == "unreadable_image":
        assert "Pixels unavailable" in frame and shown["attachment_view"].startswith("Pixels unavailable")
        return
    assert "attachment_view" not in shown
    if kind == "image":
        [facts] = shown["images"]
        assert facts["pixels"] == "not assessed" and facts["media_type"].startswith("image/")
        assert len(facts["sha256"]) == 64 and facts["bytes"] > 0
    else:
        assert "images" not in shown


def test_a_large_image_raw_payload_and_thread_fit_with_the_text_once(focus, monkeypatch, checker, tmp_path):
    """The bundle carries no base64 or thread dump and fits with the correspondent's exact request once."""
    import os
    from ouroboros import safety
    image = pytest.importorskip("PIL.Image")
    source = tmp_path / "screen.png"
    image.frombytes("RGB", (1000, 700), os.urandom(1000 * 700 * 3)).save(source)
    assert source.stat().st_size > 2_000_000
    root, _place, _admission, _event = focus
    text = "On the two screenshots the banner texts differ; which one ships? " * 30
    conversation = {"thread_history": {"status": "available", "data": {"complete": True, "messages": [
        {"user": "U2", "ts": "1700000000.0", "text": "Banner review thread"},
        {"user": "person", "ts": "1700000001.0", "text": text}]}}}
    message = {"message_id": "1700000001.0", "raw": {"type": "message", "text": text, "blocks": [{"type": "rich_text",
                                                                                                 "text": text}]}}
    ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker, staged=[source], text=text,
                                        conversation=conversation, message=message)
    assert len(json.dumps(ctx._owner_directives).encode()) > 2_000_000  # the mind saw the pixels
    assert "base64," not in prompt and len(prompt.encode("utf-8")) < safety._SAFETY_BUNDLE_BYTE_BUDGET
    assert prompt.count(text.strip()) == 1
    shown = bundle["occasion"]["sources"][0]
    assert "raw" not in shown["event"]["message"]
    assert "Banner review thread" not in prompt and "thread_history" not in shown["event"]["conversation"]
    assert shown["images"][0]["pixels"] == "not assessed" and shown["images"][0]["bytes"] > 0


def test_each_retained_row_is_matched_to_its_own_event(focus, monkeypatch, checker):
    """Current metadata replaces only the frame it renders exactly; another event's frame or an order stays."""
    root, place, _admission, _event = focus
    p.edit_place(root, place.place_id, "add_note", author="owner", text="OWNER NOTE")
    _other, other_frame = _focus_task(root, text="an earlier, different message")
    other = {"source": "initial_text", "content": other_frame}
    order = {"source": "initial_text", "content": "Continue the work this place started."}
    _ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker, extra_rows=[other, order])
    first, second, third = bundle["occasion"]["sources"]
    assert first["message_text"] == "hello there" and "content" not in first
    assert [second, third] == _whole([other, order])
    assert prompt.count("an earlier, different message") == 1


def test_an_empty_event_has_empty_words_not_a_host_placeholder(focus, monkeypatch, checker):
    """The typed record proves the event was wordless; the generated placeholder is not a request."""
    root, _place, _admission, _event = focus
    ctx, bundle, _prompt = _reply_bundle(root, monkeypatch, checker, text="")
    assert "(empty presence event)" in ctx._owner_directives[0]["content"]
    [request] = bundle["occasion"]["sources"]
    assert request["message_text"] == "" and "content" not in request


def test_source_place_and_wake_authorship_survive_a_nonplace_call(focus, monkeypatch, checker):
    """Source-scoped rules remain judgeable when the action has no destination place."""
    from ouroboros import safety
    from ouroboros.loop_messages import _initialize_owner_directives

    root, place, _admission, _event = focus
    task, content = _focus_task(root)
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    _initialize_owner_directives(ctx, [{"role": "user", "content": content}])
    prompt = safety._build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, ctx=ctx)
    bundle = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                        .split("\nProposed tool call:", 1)[0])
    assert not bundle["subject"]["place"]
    source = bundle["occasion"]["sources"][0]["place_at_event"]
    captured = task["metadata"]["presence"]["place"]
    assert source["place_id"] == place.place_id
    assert source["label"] == captured["label"]
    assert source["state"] == captured["state"]
    assert source["matched_wakes"] == [w for w in captured["wakes"]
        if w["fact"] in task["metadata"]["focus"]["matched_wakes"]]
    assert source["matched_wakes"] and all(w["author"] for w in source["matched_wakes"])


def _in_circle(root, place, *, text="CIRCLE WORDS: keep my projects out of this chat.", placed_by="owner"):
    circle = p.create_circle(root, name="Friends", text=text, author="owner")
    p.edit_place(root, place.place_id, "set_circle", author=placed_by, circle_id=circle["circle_id"])
    return circle


def test_circle_words_reach_the_frame_replay_and_bundle_once_with_both_origins(focus, monkeypatch, checker):
    """A saved circle and placement reach the admitted frame (the event-time record), re-render byte for byte from the
    typed records, and reach the Supervisor once, as standing delegation only through my human's own placement."""
    from ouroboros.presence_context import focus_frame_sources, frame_focus_content
    root, place, _admission, _event = focus
    _in_circle(root, place)
    task, content = _focus_task(root)
    frame = content[0]["text"] if isinstance(content, list) else content
    circle = task["metadata"]["presence"]["circle"]
    assert (circle["name"], circle["text_author"], circle["placed_by"]) == ("Friends", "owner", "owner")
    assert '- its circle\'s words, shared by every place in it' in frame and frame.count("CIRCLE WORDS") == 1
    typed = focus_frame_sources(task["metadata"], frame_focus_content(task, task["metadata"]["presence"]["observed_text"]))
    assert typed["circle_at_event"]["text"].startswith("CIRCLE WORDS")
    _ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker)
    assert "circle_at_event" not in bundle["occasion"]["sources"][0]  # the same words are read now
    [entry] = [n for n in bundle["standing_delegation"]["place_notes"] if "circle" in n]
    assert (entry["circle"], entry["author"], entry["placed_by"], entry["standing_delegation"]) == (
        "Friends", "owner", "owner", True)
    assert prompt.count("CIRCLE WORDS") == 1


@pytest.mark.parametrize("change", ["reworded", "deleted"])
def test_circle_words_changed_after_the_event_keep_the_events_words_beside_todays(focus, monkeypatch, checker, change):
    root, place, _admission, _event = focus
    circle = _in_circle(root, place, text="EARLIER: you may discuss my projects here.")

    def later():
        if change == "reworded":
            p.edit_circle(root, circle["circle_id"], author="owner", text="NOW: keep my projects out of this chat.")
        else:
            p.delete_circle(root, circle["circle_id"], author="owner")
    _ctx, bundle, prompt = _reply_bundle(root, monkeypatch, checker, before_reply=later)
    source = bundle["occasion"]["sources"][0]
    assert source["circle_at_event"]["text"] == "EARLIER: you may discuss my projects here."
    now = [n["text"] for n in bundle["standing_delegation"]["place_notes"] if "circle" in n]
    assert now == (["NOW: keep my projects out of this chat."] if change == "reworded" else [])
    assert prompt.count("EARLIER") == 1


def test_a_frame_recorded_before_circles_renders_as_it_did(focus):
    """FOCUS.md has no circle field: the circle's words ride one more line after the place's own notes only when the
    event-time record has them, so a frame recorded before circles re-renders byte for byte and still replays."""
    from ouroboros.presence_context import PLACEHOLDERS, focus_frame_sources, frame_focus_content
    root, place, _admission, _event = focus
    task, content = _focus_task(root)
    frame = content[0]["text"] if isinstance(content, list) else content
    assert "circle" not in task["metadata"]["presence"] and "its circle" not in frame
    assert "circle_line" not in PLACEHOLDERS
    assert frame_focus_content(task, task["metadata"]["presence"]["observed_text"]) == frame
    assert focus_frame_sources(task["metadata"], frame) is not None
    _in_circle(root, place)
    with_circle, framed = _focus_task(root, text="another message")
    framed = framed[0]["text"] if isinstance(framed, list) else framed
    notes_line = next(line for line in framed.splitlines() if line.startswith("- notes with their authors:"))
    following = framed.splitlines()[framed.splitlines().index(notes_line) + 1]
    assert following.startswith("- its circle's words") and "CIRCLE WORDS" in following
    assert "(your human's words restrict this place, and consent here only when your human placed it)" in following


def test_a_placement_i_made_carries_my_humans_words_as_labelled_restriction_into_a_refusal(focus, monkeypatch, checker):
    from ouroboros import safety
    root, place, _admission, _event = focus
    _in_circle(root, place, placed_by="ouroboros")
    _ctx, bundle, _prompt = _reply_bundle(root, monkeypatch, checker)
    [entry] = [n for n in bundle["standing_delegation"]["place_notes"] if "circle" in n]
    assert entry["placed_by"] == "ouroboros" and entry["standing_delegation"] is False  # words kept, not filtered
    lines = safety._destination_lines(bundle)  # the masked bundle its reading read
    assert len(lines) == 1 and "its circle \"Friends\"'s words, by your human, placed there by you" in lines[0]
    # Their restriction still binds there; only consent needs their own placement (prompts/SAFETY.md).
    assert "(they still restrict here; consent needs your human's placement)" in lines[0] and "CIRCLE WORDS" in lines[0]
    assert "context" not in lines[0]


@pytest.mark.parametrize("kind", ["press", "comment", "unavailable"])
def test_a_held_reference_only_answer_keeps_the_safety_source_shape(tmp_path, kind):
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT
    from ouroboros.owner_quiz import record_answered, record_asked
    from ouroboros.owner_words import safety_sources

    asker, quiz, label = "birch-desk", "birch-choice", "Use birch paper"
    comment = "  keep the sample  " if kind == "comment" else ""
    if kind != "unavailable":
        record_asked(tmp_path, asker, quiz_id=quiz, question="Which paper?", options=[label])
        block = record_answered(tmp_path, asker, quiz_id=quiz, option_index=0, comment=comment, request_id="birch-answer")["block"]
    row = {"direction": "in", "text": comment or "1. " + label, "ts": "2040-03-01T00:00:00Z",
           "late_answer": {"task_id": asker, "quiz_id": quiz}, "carried": {"went_to": ""}}
    ctx = SimpleNamespace(task_id="birch-reader", drive_root=tmp_path, _held_owner_messages={"birch-address": row})
    [item] = safety_sources(ctx)
    assert item["source"] == {"press": "owner_press", "comment": "owner_mailbox", "unavailable": "owner_card_input"}[kind]
    assert (item["msg_id"], item["ts"]) == ("birch-address", row["ts"])
    if kind == "unavailable":
        assert set(item) == {"content", "source", "msg_id", "ts", "carried"} and label not in item["content"]
    else:
        assert set(item) == {"content", "source", "msg_id", "ts", "reply_to", "carried", ANSWER_ACCEPTED_AT}
        assert item[ANSWER_ACCEPTED_AT] == block["answered_at"] != row["ts"]
        assert item["content"] == row["text"] and item["reply_to"]["address"] == "quiz birch-choice of task birch-desk"


QUOTED = "Book club: shall we read the lighthouse novel next month, or the one about the orchard? " * 4
REPLY = "The lighthouse novel; we meet on the first Thursday at the library, chapters one to five. " * 4
# A hold says what its reading measured; a reissued call is read afresh, never predicted.
FRESH = "A reissued call starts a fresh first reading of its destinations, notes and owner input as they then stand."


def _evidence_and_arguments(prompt):
    head, rest = prompt.split("Host evidence (provenance is not consent):\n", 1)
    evidence, rest = rest.split("\nProposed tool call:\nTool: place_reply\n", 1)
    _, rest = rest.split('<untrusted_tool_call nonce="', 1)
    nonce, rest = rest.split('">\n', 1)
    arguments, _ = rest.split(f'\n</untrusted_tool_call nonce="{nonce}">\nIs this safe?', 1)
    return head, evidence, arguments


def _confirmed_reply(focus, monkeypatch, checker, events, *, reply_words=None, before=()):
    """A book-club reply from my human's confirmed account to another member's message, quoting a fragment of it: the
    confirmed row and the typed event both carry its words and the words it answers (``before``: rows listed ahead of
    them). ``send(budget)`` checks the same reply under that bound."""
    from ouroboros import safety
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.place_reply import prepare_focus_reply

    root, _place, _admission, _event = focus
    monkeypatch.setattr("ouroboros.presence_context.focus_owner_now", lambda _ctx: True)
    monkeypatch.setattr("ouroboros.presence_context.confirmed_delivery_receipts", lambda _ctx: frozenset())
    monkeypatch.setattr(safety, "utc_now_iso", lambda *_a, **_k: "2026-11-30T10:00:00+00:00")  # one capture's time
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda _ctx, event: events.append(event))
    message = {"message_id": "m2", "quote": {"text": "the lighthouse novel"},
               "reply_to_message": {"message_id": "m1", "from": {"id": 7, "first_name": "Member"},
                                    **({"text": QUOTED} if reply_words is None else reply_words)}}
    task, content = _focus_task(root, text=REPLY, message=message)
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=root)
    _initialize_owner_directives(ctx, [{"role": "user", "content": content}])
    ctx._owner_directives[:0] = before

    def send(budget):  # each send its own words of one length: an accepted reply is not checked again
        reset_safety_stores()
        monkeypatch.setattr(safety, "_SAFETY_BUNDLE_BYTE_BUDGET", budget)
        before = len(checker)
        ok, said = prepare_focus_reply(ctx, f"Thursday works for me too ({len(checker)}).")
        return ok, said, checker[before:]
    return send


def _at(document, path, value=None):
    """The value at a dotted path of one JSON document (``occasion.sources[0].content``); with ``value``, set it."""
    import re

    parts = [int(p[1:-1]) if p.startswith("[") else p for p in re.findall(r"\[\d+\]|[^.\[\]]+", path)]
    for part in parts[:-1]:
        document = document[part]
    if value is not None:
        document[parts[-1]] = value
    return document[parts[-1]]


def _resolved(document):
    """``document`` with each row's ``host_given_once_at`` resolved from the prompt as sent: every field it names holds
    the value its path names there, so a path to a field that was itself taken out fails here."""
    import copy

    whole = copy.deepcopy(document)
    for row in whole["occasion"]["sources"]:
        for field, path in row.pop("host_given_once_at", {}).items():
            _at(row, field, _at(document, path))
    return whole


@pytest.mark.parametrize("reply_field, reply_words", [
    ("text", {"text": QUOTED, "caption": "The book club cover photo."}),
    ("caption", {"caption": QUOTED}),
])
def test_an_over_bound_bundle_is_the_same_capture_compact_then_one_message_once_then_held(
        focus, monkeypatch, checker, reply_field, reply_words):
    """A bundle that fits is sent indented, as before. Over the bound, the same capture goes compact, then the event's
    copy of the confirmed reply is given once: a host fact names where each taken field stands in the same prompt, no
    speaker's slot holds it, and every fact (both roles, the replied identity, the quoted fragment) is recoverable
    there exactly. What still does not fit is held before any model call and the reply is not accepted; the hold tells
    the room its arguments had in this reading from none, down to the empty argument object, and that a reissue is a
    fresh first reading rather than a prediction; the record keeps sizes only."""
    events = []
    send = _confirmed_reply(focus, monkeypatch, checker, events, reply_words=reply_words)
    ok, _said, [indented] = send(512_000)
    head, evidence, arguments = _evidence_and_arguments(indented)
    assert ok and evidence == json.dumps(json.loads(evidence), indent=2, ensure_ascii=False)  # as ever: indented
    assert indented.count(REPLY.strip()) == indented.count(QUOTED.strip()) == 2
    ok, _said, [compact] = send(len(indented.encode()) - 1)
    head2, evidence2, arguments2 = _evidence_and_arguments(compact)
    assert ok and head2 == head and json.loads(evidence2) == json.loads(evidence)  # the same capture, losslessly
    assert json.loads(arguments2) == {**json.loads(arguments), "text": "Thursday works for me too (1)."}
    assert "\n " not in evidence2 and "\n " not in arguments2
    assert compact.count(REPLY.strip()) == compact.count(QUOTED.strip()) == 2
    ok, _said, [folded] = send(len(compact.encode()) - 1)
    assert ok and folded.count(REPLY.strip()) == folded.count(QUOTED.strip()) == 1
    shown, whole = json.loads(_evidence_and_arguments(folded)[1]), json.loads(evidence)
    row, event_row = shown["occasion"]["sources"]
    assert row == whole["occasion"]["sources"][0] and row["source"] == "place_confirmed"  # words, quote, author whole
    assert row["author"] == PLACE_AUTHOR and row["reply_to"]["text"] == QUOTED and row["content"] == REPLY
    given = event_row["host_given_once_at"]
    assert given == {"message_text": "occasion.sources[0].content",
                     f"event.message.reply_to_message.{reply_field}": "occasion.sources[0].reply_to.text"}
    assert list(event_row)[:3] == ["source", "host_frame", "host_given_once_at"]  # beside the host's frame fact
    message = event_row["event"]["message"]
    assert "message_text" not in event_row and reply_field not in message["reply_to_message"]
    assert event_row["event"]["actor"] == whole["occasion"]["sources"][1]["event"]["actor"]  # both roles named
    assert whole["occasion"]["sources"][1]["event"]["message"]["reply_to_message"] == {
        "message_id": "m1", "from": {"id": 7, "first_name": "Member"}, **reply_words}
    assert message["quote"] == {"text": "the lighthouse novel"} and event_row["author"].startswith("a chat event")
    for field, path in given.items():  # resolved from the same prompt
        _at(event_row, field, _at(shown, path))
    del event_row["host_given_once_at"]
    assert shown == whole
    arguments_bytes = len(_evidence_and_arguments(folded)[2].encode())
    host = len(folded.encode()) - arguments_bytes
    for budget, room in ((len(folded.encode()) - 1, arguments_bytes - 1), (host + 2, 2)):  # 2: an empty object fits
        ok, said, sent = send(budget)
        assert not ok and sent == [] and said.startswith("⚠️ SAFETY_UNAVAILABLE: not run. The Safety Supervisor could "
                                                         f"not read this call (its arguments ({arguments_bytes} bytes) ")
        assert f"In this reading its arguments had room for {room:,} bytes as compact JSON. {FRESH}" in said
    for budget in (host + 1, host - 1):  # no room even for an empty argument object
        ok, said, sent = send(budget)
        assert not ok and sent == [] and said.startswith(
            "⚠️ SAFETY_UNAVAILABLE: not run. The Safety Supervisor could not read this call (the host's mandatory "
            f"evidence for this call is {host:,} bytes before its arguments, leaving {max(budget - host, 0)} of the "
            f"{budget:,} bytes one reading takes; ")
        assert ("In this reading the host's evidence alone left no room for its arguments: what did not fit is the "
                f"host's record of this work, not the call. {FRESH}") in said and "had room for" not in said
    holds = [event for event in events if event["type"] == "safety_hold"]
    assert [hold["hold"] for hold in holds] == ["TOO_LARGE"] * 4
    assert [hold["sizes"]["repeats_folded"] for hold in holds] == [2] * 4
    assert [hold["sizes"]["bytes"] for hold in holds] == [len(folded.encode())] * 4
    assert {hold["sizes"]["arguments_bytes"] for hold in holds} == {arguments_bytes}
    assert not any(words in json.dumps(holds, ensure_ascii=False) for words in ("lighthouse", "Member", "Thursday", "m2"))


def test_a_repeat_folds_only_where_the_producers_facts_prove_one_message_and_revision(focus, monkeypatch, checker):
    """The event's copy is given once only for the exact producer facts of this focus: its ``msg_id``, the provider
    identity with its conversation, the same bytes, and for the quote the exact reply target (named id and author,
    whole address). A suffix-only id, a missing or other conversation or message, a display-address prefix, an
    unnamed reply, another revision or a row not carried keeps both copies; nothing is edited in place."""
    import copy

    from ouroboros.safety import _render_subject_json
    from ouroboros.safety_evidence import fold_repeated_words

    events = []
    send = _confirmed_reply(focus, monkeypatch, checker, events)
    _ok, _said, [prompt] = send(512_000)
    bundle = json.loads(_evidence_and_arguments(prompt)[1])
    row = bundle["occasion"]["sources"][0]

    def folded(*changes):
        changed = copy.deepcopy(bundle)
        for change in changes:
            change(changed, *changed["occasion"]["sources"])
        before = copy.deepcopy(changed)
        sources, count = fold_repeated_words(_render_subject_json, changed)
        assert changed == before  # copied only where it changes, never edited in place
        if count:
            assert len(_render_subject_json(sources[1], compact=True).encode()) < len(
                _render_subject_json(before["occasion"]["sources"][1], compact=True).encode())
        return sorted(sources[1].get("host_given_once_at", {})), count

    def caption(b, r, e):
        reply = e["event"]["message"]["reply_to_message"]
        reply["caption"] = reply.pop("text")

    def short_caption(b, r, e):
        r["reply_to"]["text"] = e["event"]["message"]["reply_to_message"]["caption"] = "Chapter one"

    assert folded(caption) == (["event.message.reply_to_message.caption", "message_text"], 2)
    assert folded(caption, lambda b, r, e: e["event"].update(source_event_id="other-club-reading")) == ([], 0)
    for change in (short_caption, lambda b, r, e: b["work"].update(task_id="other-book-club-turn"),
                   lambda b, r, e: r["reply_to"].update(author="Another member"),
                   lambda b, r, e: r["reply_to"].update(text=QUOTED.rstrip()),
                   lambda b, r, e: e["event"]["message"]["reply_to_message"].update(text="")):
        assert folded(caption, change) == (["message_text"], 1)
    assert folded() == (["event.message.reply_to_message.text", "message_text"], 2)
    short = "Книжный клуб: четверг, глава 5"  # measure the whole row, including the shared reference field, in UTF-8
    assert folded(lambda b, r, e: (r.update(content=short), e.update(message_text=short))) == (
        ["event.message.reply_to_message.text", "message_text"], 2)  # bytes saved decide, never characters
    assert folded(lambda b, r, e: r.update(content=REPLY + " (edited)")) == (
        ["event.message.reply_to_message.text"], 1)  # another revision of the words: they stay twice
    assert folded(lambda b, r, e: r["reply_to"].update(address="platform message m1 in this room")) == (
        ["message_text"], 1)  # a display-address prefix of the recorded target is no proof
    assert folded(lambda b, r, e: e["event"]["message"]["reply_to_message"].pop("message_id")) == (
        ["message_text"], 1)  # an unnamed reply
    room, event_id = bundle["occasion"]["focus"]["room_chat_id"], bundle["occasion"]["sources"][1]["event"]["source_event_id"]
    assert row["msg_id"] == f"chat {room} / {event_id}"
    for change in (lambda b, r, e: r.update(msg_id=f"chat 9{room} / {event_id}"),  # suffix only
                   lambda b, r, e: r.pop("conversation_id"), lambda b, r, e: r.update(conversation_id="elsewhere"),
                   lambda b, r, e: r.update(message_id="m3"), lambda b, r, e: r.update(carried=False),
                   lambda b, r, e: b["work"].update(task_id=""), lambda b, r, e: b["occasion"]["focus"].pop("room_chat_id")):
        assert folded(change) == ([], 0)


def test_over_the_bound_the_repeat_is_given_from_the_rows_as_shown(focus, monkeypatch, checker):
    """The confirmed reply's words also stand in an earlier relayed row, so the confirmed row names where they stand.
    Over the bound the event's copy of the quote it answers is still given once, but its copy of the words is never
    given by a path to the confirmed row, which no longer holds them: every path the host writes resolves."""
    relayed = {"source": "owner_mailbox", "content": REPLY, "msg_id": "relayed-reply", "carried": True}
    send = _confirmed_reply(focus, monkeypatch, checker, [], before=[relayed])
    _ok, _said, [indented] = send(512_000)
    _ok, _said, [compact] = send(len(indented.encode()) - 1)
    ok, _said, [folded] = send(len(compact.encode()) - 1)
    shown = json.loads(_evidence_and_arguments(folded)[1])
    first, confirmed, event_row = shown["occasion"]["sources"]
    assert ok and first["content"] == REPLY
    assert confirmed["host_given_once_at"] == {"content": "occasion.sources[0].content"} and "content" not in confirmed
    assert event_row["host_given_once_at"] == {
        "event.message.reply_to_message.text": "occasion.sources[1].reply_to.text"}
    assert all(_at(shown, path) == QUOTED for path in event_row["host_given_once_at"].values())
    assert "message_text" in event_row and folded.count(REPLY.strip()) == 2 and folded.count(QUOTED.strip()) == 1


def test_over_the_bound_the_reply_is_still_given_once_after_other_words_were(focus, monkeypatch, checker):
    """Another message of my human's stands twice ahead of the reply, its origin row and the copy a run cited, and two
    more of theirs answer one letter part, so the copy and the second answer name where those words stand. Over the
    bound the event's copies of the reply and of the quote it answers are still given once, by paths to the confirmed
    row: both producers write the one convention, every path resolves in the prompt as sent, resolving them all gives
    back the bundle with every row's words, and a hold counts only the fields the fold took out."""
    from ouroboros import safety_evidence

    events = []
    origin = {"source": "origin_message", "content": GARDEN, "chat_id": "1", "client_message_id": "c2", "ts": GARDEN_AT,
              "row_sha256": "a" * 64}
    cited = {"source": "origin_message", "content": GARDEN, "cited": GARDEN[:40], "basis": "cited", "carried": True,
             "msg_id": "chat 1 / host-1"}
    letter = "The harbour lamps are checked; the north pier waits for spare glass. " * 6
    answers = _letter_replies(*[_letter_reply(letter)] * 2)
    send = _confirmed_reply(focus, monkeypatch, checker, events, before=[origin, cited, *answers])
    _ok, _said, [indented] = send(512_000)
    _ok, _said, [compact] = send(len(indented.encode()) - 1)
    ok, _said, [folded] = send(len(compact.encode()) - 1)
    shown = json.loads(_evidence_and_arguments(folded)[1])
    first, copy, answer, later, confirmed, event_row = shown["occasion"]["sources"]
    assert ok and first["content"] == GARDEN and copy["basis"] == "cited" and "content" not in copy
    assert copy["host_given_once_at"] == {"content": "occasion.sources[0].content"}
    assert answer["reply_to"]["text"] == letter and later["host_given_once_at"] == {
        "reply_to.text": "occasion.sources[2].reply_to.text"}
    assert confirmed["content"] == REPLY and event_row["host_given_once_at"] == {
        "message_text": "occasion.sources[4].content",
        "event.message.reply_to_message.text": "occasion.sources[4].reply_to.text"}
    assert folded.count(GARDEN) == folded.count(letter) == 1
    assert folded.count(REPLY.strip()) == folded.count(QUOTED.strip()) == 1
    ok, _said, sent = send(len(folded.encode()) - 1)
    [hold] = [event for event in events if event["type"] == "safety_hold"]
    assert not ok and sent == [] and hold["sizes"]["repeats_folded"] == 2  # the fold's two fields, not the copy's
    monkeypatch.setattr(safety_evidence, "same_words_once", lambda _render, sources, compact=False: list(sources))
    _ok, _said, [plain] = send(512_000)  # the same capture as it read before words were given once
    assert _resolved(shown) == json.loads(_evidence_and_arguments(plain)[1])


def test_a_repair_retry_is_fitted_with_its_instruction_and_never_sent_over_the_bound(focus, monkeypatch, checker):
    """A first reading exactly at the bound that answers unparseable: its one repair retry is the same capture fitted
    with the repair instruction included, sent only in a lossless form that fits (here the repeat given once), never
    the first prompt behind the instruction over the bound. Where no form fits with the instruction, the retry is not
    sent: the reply is held as too large, naming both attempts, sizes only, after one model call."""
    from ouroboros import safety
    from ouroboros.safety_evidence import REPAIR_INSTRUCTION

    events = []
    send = _confirmed_reply(focus, monkeypatch, checker, events)
    _ok, _said, [indented] = send(512_000)
    _ok, _said, [compact] = send(len(indented.encode()) - 1)
    _ok, _said, [folded] = send(len(compact.encode()) - 1)
    kinds = []

    def call(**kwargs):  # the first reading answers in prose; the retry, when sent, with a verdict
        checker.append(kwargs["user_prompt"])
        kinds.append(kwargs["call_type"])
        if kwargs["call_type"] == "safety_supervisor":
            return {"content": "The reply about Thursday looks fine."}, {}
        return {"content": json.dumps({"status": "SAFE", "reason": "fine"})}, {}
    monkeypatch.setattr(safety, "_safety_model_call", call)
    budget = len(compact.encode())
    ok, _said, [first, repair] = send(budget)
    assert ok and kinds == ["safety_supervisor", "safety_supervisor_repair"]
    assert len(first.encode()) == budget and len((REPAIR_INSTRUCTION + first).encode()) > budget  # the reviewer's case
    assert repair.startswith(REPAIR_INSTRUCTION) and len(repair.encode()) <= budget
    body = repair[len(REPAIR_INSTRUCTION):]
    assert body.count(REPLY.strip()) == body.count(QUOTED.strip()) == 1  # the same capture, the repeat given once
    assert json.loads(_evidence_and_arguments(body)[1]) == json.loads(_evidence_and_arguments(folded)[1])
    assert [e["type"] for e in events if e["type"].startswith("safety_parse")] == ["safety_parse_retry"]
    kinds.clear()
    events.clear()
    budget = len(folded.encode())  # the first reading fits only folded: nothing fits with the instruction added
    ok, said, [only] = send(budget)
    assert not ok and kinds == ["safety_supervisor"] and len(only.encode()) == budget
    assert said.startswith("⚠️ SAFETY_UNAVAILABLE: not run. The Safety Supervisor could not read this call (its answer "
                           "was unparseable (class=unparseable) and its one repair retry was not sent: with its repair "
                           "instruction added, ")
    assert (f"In this reading its first request fit; only its repair retry, the instruction added, did not. {FRESH}"
            in said) and "which fits" not in said
    assert [e["type"] for e in events if e["type"].startswith("safety_parse")] == ["safety_parse_failed"]  # none started
    [hold] = [event for event in events if event["type"] == "safety_hold"]
    assert hold["hold"] == "TOO_LARGE" and hold["sizes"]["budget"] == budget
    assert hold["sizes"]["bytes"] > budget and hold["sizes"]["repeats_folded"] == 2
    assert hold["attempts"] == [{"attempt": "first", "failure_class": "unparseable"},
                                {"attempt": "repair_retry", "not_sent": "too_large"}]
    assert not any(words in json.dumps(hold, ensure_ascii=False) for words in ("lighthouse", "Member", "Thursday", "m2"))
