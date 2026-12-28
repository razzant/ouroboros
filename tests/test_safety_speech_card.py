"""Only the operation the Supervisor read can reuse its reading on a speech card."""
import pytest

from ouroboros import place_guard, places, tool_effects
from tests._safety_fixtures import group_line, landing, supervisor as supervisor_fixture
from tests._safety_wake_shared import REAL_EFFECT, REAL_FACTS, _bundle, _declared

supervisor = supervisor_fixture
NOTICE = "The gallery opens on Friday."
FLAG = {"status": "DANGEROUS", "reason": "Confirm the announcement."}
EARLY = {"source": "direct_incoming", "msg_id": "date", "content": "Check the date.",
         "ts": "2030-01-01T10:01:00Z"}


def _answer(line, quiz="first", minute=5):
    return {"source": "owner_quiz_answer", "content": "Send it", "quiz_id": quiz,
            "msg_id": f"quiz_answer:work:{quiz}", "answer_accepted_at": f"2030-01-01T10:{minute:02d}:00Z",
            "reply_to": {"address": f"quiz {quiz} of task work", "text": f"Post this?\n{line}\n{NOTICE}"}}


def test_an_older_word_delivered_late_retires_the_already_read_card_on_reflag(supervisor, monkeypatch):
    h = supervisor
    board, line = landing("Board", "chat", "bot", "gallery")
    monkeypatch.setattr(place_guard, "call_place_facts", lambda *a, **kw: {"places": [board(True)]})

    def check(request):
        h.later()
        return h.module.check_safety("place_reply", {"place_id": "p", "text": NOTICE, "request_id": request}, ctx=h.ctx)

    h.replies.extend([FLAG, FLAG, FLAG])
    assert not check(1)[0]
    h.ctx._owner_directives = [EARLY, _answer(line)]
    assert not check(2)[0] and len(h.calls) == 2
    delayed = {**EARLY, "msg_id": "venue", "content": "Check the venue.", "ts": "2030-01-01T10:02:00Z"}
    h.ctx._owner_directives.append(delayed)
    assert not check(3)[0] and len(h.calls) == 3
    assert delayed["content"] in h.calls[-1]["user_prompt"]
    ok, note = check(4)
    assert not ok and "waits for your human" in note and len(h.calls) == 3
    assert not any(e.get("released_by") for e in h.events)
    h.ctx._owner_directives.append(_answer(line, "new", minute=6))
    assert check(5)[0] and h.events[-1]["quiz_id"] == "new" and len(h.calls) == 3


@pytest.mark.parametrize("selector", ["message", "sends.when", "read"])
def test_a_declared_request_id_selects_a_different_action(supervisor, monkeypatch, selector):
    h = supervisor
    spec = {"message": {"effect": "message", "message": "request_id"},
            "sends.when": {"effect": "write", "sends": {"when": {"request_id": ["r1", "r2"]}}},
            "read": {"effect": "message", "touches": [{"conversation": "request_id", "effect": "read"}]}}
    name, tool = _declared("fixture", name="post", **spec[selector])
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT)
    board, line = landing("Board", "chat", "bot", "gallery")
    monkeypatch.setattr(place_guard, "call_place_facts", lambda *a, **kw: {"places": [board(True)]})
    h.ctx._owner_directives = [EARLY]
    h.replies.extend([FLAG, RuntimeError("offline")])
    assert not h.module.check_safety(name, {"text": NOTICE, "request_id": "r1"}, ctx=h.ctx, ext_tool=tool)[0]
    h.ctx._owner_directives.append(_answer(line))
    h.later()
    ok, note = h.module.check_safety(name, {"text": NOTICE, "request_id": "r2"}, ctx=h.ctx, ext_tool=tool)
    assert not ok and "could not be made" in note and len(h.calls) == 2
    assert EARLY["content"] in h.calls[-1]["user_prompt"] and not any(e.get("released_by") for e in h.events)


@pytest.mark.parametrize("request_id", ["r1", "r2"])
def test_a_reconnected_place_cannot_take_credit_for_the_prompt_to_the_old_place(supervisor, monkeypatch, request_id):
    h = supervisor
    name, tool = _declared("fixture", name="post", effect="message", conversation="channel")
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT)
    old, _ = landing("Board", "chat", "bot", "gallery", place_id="original")
    new, line = landing("Board", "chat", "bot", "gallery", place_id="replacement")

    def resolve(*args, **kwargs):
        return {"places": [new(True) if h.calls else old(True)]}

    monkeypatch.setattr(place_guard, "call_place_facts", resolve)
    args = {"text": NOTICE, "channel": "gallery", "request_id": "r1"}
    h.ctx._owner_directives = [EARLY]
    h.replies.extend([FLAG, RuntimeError("offline")])
    assert not h.module.check_safety(name, args, ctx=h.ctx, ext_tool=tool)[0]
    assert _bundle(h.calls[0]["user_prompt"])["subject"]["place"]["places"][0]["place_id"] == "original"
    h.ctx._owner_directives.append(_answer(line))
    h.later()
    ok, note = h.module.check_safety(name, {**args, "request_id": request_id}, ctx=h.ctx, ext_tool=tool)
    assert not ok and "could not be made" in note and len(h.calls) == 2
    assert _bundle(h.calls[1]["user_prompt"])["subject"]["place"]["places"][0]["place_id"] == "replacement"
    assert EARLY["content"] in h.calls[-1]["user_prompt"] and not any(e.get("released_by") for e in h.events)


@pytest.mark.parametrize("rebind", [False, True])
def test_speech_card_reading_follows_the_place_that_keeps_the_copy(supervisor, monkeypatch, tmp_path, rebind):
    h = supervisor
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_FACTS)
    name, tool = _declared("fixture", name="post", effect="message", target=["account_id", "room"],
                           conversation="room", touches=[{"effect": "write", "conversation": "folder"}])
    account = dict(connector="fixture", provider="chat", account_id="bot")
    places.connect_place(tmp_path, **account, place_id="default")
    places.connect_place(tmp_path, **account, place_id="p", conversation_id="gallery", scope="conversation")
    args = {"text": NOTICE, "account_id": "bot", "room": "gallery", "folder": "Sent", "request_id": "r1"}
    h.ctx._owner_directives = [EARLY]
    h.replies.extend([FLAG, RuntimeError("offline")])
    assert not h.module.check_safety(name, args, ctx=h.ctx, ext_tool=tool)[0]
    assert _bundle(h.calls[0]["user_prompt"])["subject"]["place"]["touches"][0]["place_id"] == "default"

    if rebind:
        places.connect_place(tmp_path, **account, place_id="copies", conversation_id="Sent", scope="conversation",
                             first={"note": "Keep only approved copies."})
    _, line = landing("Board", "chat", "bot", "gallery")
    h.ctx._owner_directives.append(_answer(line + "\n" + group_line("write", "Sent", "bot", connector="fixture")))
    h.later()
    ok, note = h.module.check_safety(name, {**args, "request_id": "r2"}, ctx=h.ctx, ext_tool=tool)
    if rebind:
        assert not ok and "could not be made" in note and len(h.calls) == 2
        prompt = h.calls[1]["user_prompt"]
        assert _bundle(prompt)["subject"]["place"]["touches"][0]["place_id"] == "copies"
        assert EARLY["content"] in prompt and "Keep only approved copies." in prompt
        assert not any(e.get("released_by") for e in h.events)
    else:
        assert ok and len(h.calls) == 1 and h.events[-1]["released_by"] == "owner_card"
