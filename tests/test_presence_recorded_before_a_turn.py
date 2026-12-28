"""A connector whose people wait for room has their messages recorded at once and asks for the turns later
(``stop_after``); the turn that begins takes what its person had written by then as its first mail (``followers``)."""
from types import SimpleNamespace

import pytest

from ouroboros import places
from ouroboros.dialogue_provenance import dialogue_text
from ouroboros.place_intake import recorded_elsewhere
from ouroboros.presence_runner import presence_turn_task_id
from tests._dialogue import chat_rows
from tests.test_conversation_lane_presence import lane as lane  # noqa: F401 -- fixture
from tests.test_owner_wait_pool import pool as pool  # noqa: F401 -- fixture
from tests.test_place_custody_revision import (
    BARRIER, arrivals_seen, author_readers, finish_call, held, inflight, post, post_later, probe_call, settled, turn_ref,
    v2 as v2, wait_until)
from tests.test_place_focus import focus as focus  # noqa: F401 -- fixture


def recorded(h, number):
    return {"ok": True, "status": "recorded", "turn_ref": turn_ref(h, number)}


def own_folder(h):
    """The connector's own folder, where it keeps what it downloaded."""
    folder = h.root / "state" / "skills" / "bridge"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def words_in_the_room(h):
    return [row["text"] for row in chat_rows(h.root) if row.get("direction") == "in"]


def seen(messages):
    return [arrival["source_event_id"] for arrival in arrivals_seen(messages)]


@pytest.mark.parametrize("step", ["record", "hearing"])
def test_a_message_that_waits_for_room_is_in_its_room_at_once_and_its_turn_is_asked_for_later(v2, monkeypatch, step):
    h, asked = v2, []
    allow = h.host.rate_limiter.allow
    monkeypatch.setattr(h.host.rate_limiter, "allow", lambda key: asked.append(key) or allow(key))
    for _again in range(2):  # a restarted connector asks once more: the same answer, one row
        waiting = post(h, 1, "When do you open?", extra={"stop_after": step})
        assert (waiting.status_code, waiting.json()) == (200, recorded(h, 1))
    row, = chat_rows(h.root)  # other work sees it, and that it is not simply unanswered
    assert dialogue_text(row).startswith("When do you open?") and "[Recorded ahead of its own turn, if it gets one]" in dialogue_text(row)
    assert h.agents == [] and h.host.presence_turns.live() == [] and inflight(h) == 0
    assert "bridge:presence" not in asked  # the wait costs none of the turns' own request limit
    h.script = [finish_call("At nine.")]
    assert post(h, 1, "When do you open?").json()["status"] == "continuing"
    assert settled(h, turn_ref(h, 1))["text"] == "At nine."
    assert words_in_the_room(h) == ["When do you open?"]


def test_a_running_author_takes_a_heard_message_and_not_one_that_is_only_recorded(v2):
    """An event behind an unfinished one is only recorded: nobody may take it before the one it follows."""
    import threading

    h, go = v2, threading.Event()
    h.script = [held(go, probe_call()), finish_call("Both answered.")]
    assert post(h, 1, "Hello").json()["status"] == "continuing"
    wait_until(lambda: len(h.calls) == 1, "the first model call")
    assert post(h, 2, "Only recorded", extra={"stop_after": "record"}).json() == recorded(h, 2)
    taken = post(h, 3, "And one more thing", extra={"stop_after": "hearing"}).json()
    assert (taken["status"], taken["outcome"]) == ("completed", "silent")
    go.set()
    assert settled(h, turn_ref(h, 1))["text"] == "Both answered."
    assert seen(h.calls[1]) == ["chat:a:3"] and len(h.agents) == 1


def test_an_early_request_for_an_event_whose_turn_is_starting_neither_waits_nor_counts(v2, monkeypatch):
    """A connector that restarted asks early about an event whose turn it had begun: the ordinary request joins that turn."""
    h, allow = v2, v2.host.rate_limiter.allow
    h.startup.clear()
    h.script = [finish_call("At nine.")]
    thread, box = post_later(h, 1)
    try:
        assert h.bound.wait(BARRIER)
        monkeypatch.setattr(h.host.rate_limiter, "allow", lambda key: key != "bridge:presence" and allow(key))
        assert post(h, 1, extra={"stop_after": "hearing"}).json() == recorded(h, 1)
    finally:
        monkeypatch.setattr(h.host.rate_limiter, "allow", allow)
        h.startup.set()
        thread.join(BARRIER)
    assert box["response"].json()["status"] == "continuing" and settled(h, turn_ref(h, 1))["text"] == "At nine."


EVERY_CHAT = {"connector": "bridge", "provider": "chat", "account_id": "a", "wakes": ["mention"]}


@pytest.mark.parametrize("then,fields", [("", {}), ("set_state", {"state": "paused"}), ("disconnect", {})])
def test_messages_keep_the_place_they_were_recorded_under_when_their_chat_is_connected_separately(v2, then, fields):
    """The closer place would give them other ids: a turn that found nothing of theirs, or a second answer. An answer once
    given stands, whatever became of the place that gave it."""
    h = v2
    wide = places.connect_place(h.root, **EVERY_CHAT)
    assert post(h, 1, "Hello", room="own", extra={"stop_after": "hearing"}).json()["status"] == "recorded"
    assert post(h, 2, "do you bake?", room="own", extra={"stop_after": "record"}).json()["status"] == "recorded"
    closer = places.connect_place(h.root, conversation_id="own", scope="conversation", **EVERY_CHAT)
    h.script = [finish_call("Every day."), finish_call("In the closer place.")]
    begun = post(h, 1, "Hello", room="own", extra={"followers": ["chat:a:2"]}).json()
    assert settled(h, begun["turn_ref"])["text"] == "Every day." and seen(h.calls[0]) == ["chat:a:2"]
    wait_until(lambda: not h.host.presence_turns.live(), "the turn's end")
    if then:
        places.edit_place(h.root, wide.place_id, then, author="owner", **fields)
    later = post(h, 2, "do you bake?", room="own").json()  # sent on late, after a restart of its connector
    assert (later["status"], later["outcome"]) == ("completed", "silent") and len(h.calls) == 1
    other = post(h, 2, "something else", room="own")  # the same id under other words is no repeat of it
    assert (other.status_code, other.json()["code"]) == (409, "presence_event_identity_conflict")
    unlike = SimpleNamespace(place=closer, transport_skill="another-bridge")  # each connector has its own events
    assert recorded_elsewhere(h.root, SimpleNamespace(conversation_key="chat:a:own:0", source_event_id="chat:a:2"),
                              unlike) == ("", None)
    new = post(h, 3, "and cakes?", room="own").json()
    assert new["turn_ref"] == presence_turn_task_id(closer.place_id, "chat:a:3")
    assert settled(h, new["turn_ref"])["text"] == "In the closer place."


def test_a_message_recorded_under_a_place_that_is_paused_since_is_answered_by_the_closer_one(v2):
    h = v2
    wide = places.connect_place(h.root, **EVERY_CHAT)
    assert post(h, 1, "do you bake?", room="own", extra={"stop_after": "hearing"}).json()["status"] == "recorded"
    places.connect_place(h.root, conversation_id="own", scope="conversation", **EVERY_CHAT)
    places.edit_place(h.root, wide.place_id, "set_state", author="owner", state="paused")
    h.script = [finish_call("Every day.")]
    begun = post(h, 1, "do you bake?", room="own").json()
    assert begun["status"] == "continuing" and settled(h, begun["turn_ref"])["text"] == "Every day."
    assert words_in_the_room(h) == ["do you bake?"] and len(h.calls) == 1


def test_a_message_that_wakes_nobody_is_settled_by_its_hearing(v2):
    h = v2
    heard = post(h, 1, "Chatter", facts=(), extra={"stop_after": "hearing"}).json()
    assert (heard["status"], heard["outcome"]) == ("completed", "silent")
    assert post(h, 1, "Chatter", facts=()).json()["outcome"] == "silent" and h.agents == []


def test_the_turn_that_begins_reads_all_its_person_had_written_and_answers_the_last(v2):
    """A bare greeting got its answer while the question and its file still lay in the connector."""
    h, folder = v2, own_folder(v2)
    (folder / "cv.txt").write_text("Ten years of baking.", encoding="utf-8")
    question = {"staged": [str(folder / "cv.txt")]}
    assert post(h, 1, "/start", extra={"stop_after": "hearing"}).json() == recorded(h, 1)
    assert post(h, 2, "Good day", extra={"stop_after": "record"}).json() == recorded(h, 2)
    assert post(h, 3, "Do you need a baker?", extra={"stop_after": "record"}, **question).json() == recorded(h, 3)
    h.script = [finish_call("Yes, come on Monday.")]
    begun = post(h, 1, "/start", extra={"followers": ["chat:a:2", "chat:a:3"]}).json()
    assert begun["status"] == "continuing"
    for number, words, more in ((2, "Good day", {}), (3, "Do you need a baker?", question)):  # sent on as usual
        later = post(h, number, words, **more).json()
        assert (later["status"], later["outcome"], later["text"]) == ("completed", "silent", "")
    late = settled(h, turn_ref(h, 1))
    assert late["text"] == "Yes, come on Monday." and late["reply_anchor"]["source_event_id"] == "chat:a:3"
    assert len(h.calls) == 1 and len(h.agents) == 1  # one turn, and its answer was never reopened
    assert seen(h.calls[0]) == ["chat:a:2", "chat:a:3"]
    assert [row["label"] for row in arrivals_seen(h.calls[0])[1]["attachment_manifest"]] == ["cv.txt"]
    assert words_in_the_room(h) == ["/start", "Good day", "Do you need a baker?"]


def test_the_file_of_a_later_message_is_named_by_the_path_that_reads_it(v2):
    """Files often repeat a name. A relative one names the reader's own store: there it opened the earlier draft."""
    h, drafts = v2, own_folder(v2)
    for number, words in ((1, "The first draft."), (2, "The corrected draft.")):
        (drafts / str(number)).mkdir()
        (drafts / str(number) / "0-cv.txt").write_text(words, encoding="utf-8")
    first, second = ({"staged": [str(drafts / str(number) / "0-cv.txt")]} for number in (1, 2))
    assert post(h, 2, "take this one", extra={"stop_after": "record"}, **second).json() == recorded(h, 2)
    h.script = [finish_call("Thank you.")]
    assert post(h, 1, "my cv", extra={"followers": ["chat:a:2"]}, **first).json()["status"] == "continuing"
    assert settled(h, turn_ref(h, 1))["text"] == "Thank you."
    file, = arrivals_seen(h.calls[0])[0]["attachment_manifest"]
    assert (file["label"], file["status"]) == ("0-cv.txt", "staged") and not {"root", "relpath"} & set(file)
    reader = author_readers(h, turn_ref(h, 1))
    assert "The corrected draft." in reader.execute("read_file", {"path": file["abs_path"]})


def test_an_author_that_comes_back_reads_a_message_recorded_meanwhile_and_does_not_answer_for_it(v2):
    from ouroboros import presence_continuation as continuation

    h, author = v2, SimpleNamespace(task_metadata={})
    event = SimpleNamespace(conversation_key="chat:a:r:0", provider="chat", account_id="a", conversation_id="r",
                            thread_id="", conversation={})
    left = continuation.ReviewWaitBinding(None, h.root, "waiting", "identity", event,
                                          cursor=continuation._chat_cursor(h.root))
    assert post(h, 2, "my question", extra={"stop_after": "record"}).json() == recorded(h, 2)
    note = continuation.reentry_note(left, author)
    assert '(event chat:a:2, recorded ahead of its own turn, if it gets one): "my question"' in note
    continuation.covered_send(author, lambda: ({"content": "read"}, 0.0, "full"))
    own = {"source_event_id": "chat:a:1", "message": {"message_id": "1"}}
    assert continuation.reply_anchor(author, {"presence_continuation_version": 2, "presence": {"event": own}}) == own


def test_a_follower_the_host_never_recorded_ends_the_first_mail_and_the_rest_come_as_usual(v2):
    import threading

    h, go = v2, threading.Event()
    for number in (2, 4):
        assert post(h, number, f"Words {number}", extra={"stop_after": "record"}).json() == recorded(h, number)
    assert post(h, 5, "Another room", room="r2", extra={"stop_after": "record"}).status_code == 200
    h.script = [held(go, probe_call()), finish_call("All answered.")]
    begun = post(h, 1, "/start", extra={"followers": ["chat:a:2", "chat:a:5", "chat:a:4"]})
    assert begun.json()["status"] == "continuing"
    wait_until(lambda: len(h.calls) == 1, "the first model call")
    assert seen(h.calls[0]) == ["chat:a:2"]
    assert post(h, 4, "Words 4").json()["outcome"] == "silent"  # taken by the running author, as ever
    go.set()
    assert settled(h, turn_ref(h, 1))["text"] == "All answered." and seen(h.calls[1]) == ["chat:a:2", "chat:a:4"]
    assert len(h.agents) == 1


def test_a_follower_settled_meanwhile_keeps_its_answer_and_is_not_read_as_new(v2):
    h = v2
    assert post(h, 2, "Chatter", facts=(), extra={"stop_after": "hearing"}).json()["outcome"] == "silent"
    assert post(h, 3, "And a question", extra={"stop_after": "record"}).json() == recorded(h, 3)
    h.script = [finish_call("Hello.")]
    assert post(h, 1, "/start", extra={"followers": ["chat:a:2", "chat:a:3"]}).json()["status"] == "continuing"
    assert settled(h, turn_ref(h, 1))["text"] == "Hello." and seen(h.calls[0]) == ["chat:a:3"]


def test_a_follower_that_has_a_turn_of_its_own_is_not_answered_again(v2):
    h = v2
    h.script = [finish_call("At nine."), finish_call("Hello.")]
    assert post(h, 2, "When do you open?").json()["status"] == "continuing"
    assert settled(h, turn_ref(h, 2))["text"] == "At nine."
    wait_until(lambda: not h.host.presence_turns.live(), "the first turn's end")
    assert post(h, 1, "/start", extra={"followers": ["chat:a:2"]}).json()["status"] == "continuing"
    assert settled(h, turn_ref(h, 1))["text"] == "Hello." and seen(h.calls[1]) == []


def test_a_failure_to_take_the_first_mail_never_ends_the_turn(v2, monkeypatch):
    from ouroboros import place_intake

    h = v2
    assert post(h, 2, "Good day", extra={"stop_after": "record"}).json() == recorded(h, 2)
    monkeypatch.setattr(place_intake, "_captured_arrival", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk")))
    h.script = [finish_call("Hello.")]
    assert post(h, 1, "/start", extra={"followers": ["chat:a:2"]}).json()["status"] == "continuing"
    assert settled(h, turn_ref(h, 1))["text"] == "Hello." and seen(h.calls[0]) == []


@pytest.mark.parametrize("extra,version", [
    ({"stop_after": "tomorrow"}, 2), ({"stop_after": True}, 2), ({"followers": "chat:a:2"}, 2),
    ({"followers": ["chat:a:1"]}, 2), ({"followers": ["chat:a:2", "chat:a:2"]}, 2), ({"followers": [""]}, 2),
    ({"followers": [f"chat:a:{n}" for n in range(2, 23)]}, 2), ({"followers": ["chat:a:2"]}, 1),
    ({"followers": ["chat:a:2"], "stop_after": "record"}, 2),
])
def test_a_malformed_step_is_refused_before_anything_is_recorded(v2, extra, version):
    refused = post(v2, 1, "Hello", version=version, extra=extra)
    assert (refused.status_code, refused.json()["code"], refused.json()["disposition"]) == (
        400, "presence_payload_invalid", "rejected")
    assert words_in_the_room(v2) == [] and v2.agents == []


def test_the_host_says_which_steps_it_offers(v2):
    from tests.test_place_custody_revision import V2_HEADERS

    assert v2.client.get("/identity", headers=V2_HEADERS).json()["presence_stop_after"] == ["record", "hearing"]
