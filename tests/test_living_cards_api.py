"""Living cards over HTTP: the read API, the app bytes, pins on Widgets, and owner presses.

A press is the owner's act: recorded first (idempotent per ``request_id``; ``once``
keeps the first), then delivered into the authoring task's mailbox as ``card_input``
(a paused, held or queued author keeps it until it reads it) or, once that task ended,
as the owner's own message in the card's chat.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.card_store import load_card, pinned_cards, store_app_bytes, write_card
from ouroboros.gateway.cards import PINNED_CARDS_SKILL, card_routes
from tests._dialogue import isolated_retry  # noqa: F401 - isolate the held publication and its drain

ACTION = {"type": "action", "label": "Book it", "submit": {"id": "book"}}
FORM = {"type": "form", "title": "Dates", "fields": [{"name": "from"}, {"name": "to"}],
        "submit": {"id": "dates", "once": True}}


def _component_card(root, *, chat_id=1, task_id="task-1"):
    return write_card(root, chat_id=chat_id, task_id=task_id, title="Flights", fallback_text="A or B",
                      kind="components", body={"components": [ACTION, FORM], "data": {"rows": []}})


def _app_card(root, page=b"<!doctype html><script>alert(1)</script>"):
    return write_card(root, chat_id=1, task_id="task-1", title="Dice", fallback_text="A dice roller",
                      kind="app", body={"app": store_app_bytes(root, page)})


@pytest.fixture
def client(tmp_path, monkeypatch):
    import ouroboros.gateway.ws as ws
    from ouroboros.gateway.widgets import api_widgets

    broadcasts = []

    async def _capture(message):
        broadcasts.append(message)

    monkeypatch.setattr(ws, "broadcast_ws", _capture)
    app = Starlette(routes=[*card_routes(), Route("/api/widgets", endpoint=api_widgets, methods=["GET"])])
    app.state.drive_root = tmp_path
    test_client = TestClient(app)
    test_client.broadcasts = broadcasts
    return test_client


# --- read API ---------------------------------------------------------------------------------

def test_a_card_reads_back_with_its_body_and_press_summary(tmp_path, client):
    card = _component_card(tmp_path)
    response = client.get(f"/api/cards/{card['card_id']}")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["components"] == [ACTION, FORM] and body["data"] == {"rows": []}
    assert (body["kind"], body["title"], body["revision"], body["pinned"]) == ("components", "Flights", 1, False)
    assert body["submissions_summary"] == [] and body["submissions_dropped"] == 0 and "app" not in body
    missing = client.get("/api/cards/card_0000000000000000")
    assert missing.status_code == 404 and missing.json()["reason_code"] == "card_not_found"
    assert client.get("/api/cards/..%2Fstate").status_code == 404


def test_an_app_is_served_as_inert_text_never_as_a_page(tmp_path, client):
    page = b"<!doctype html><script>alert(1)</script>"
    card = _app_card(tmp_path, page)
    view = client.get(f"/api/cards/{card['card_id']}").json()
    assert view["app"]["url"] == f"/api/cards/{card['card_id']}/app" and view["app"]["size"] == len(page)
    served = client.get(view["app"]["url"])
    assert served.status_code == 200 and served.content == page
    assert served.headers["content-type"] == "text/plain; charset=utf-8"
    assert served.headers["x-content-type-options"] == "nosniff" and served.headers["cache-control"] == "no-store"
    component = _component_card(tmp_path)
    assert client.get(f"/api/cards/{component['card_id']}/app").status_code == 404


# --- pins -------------------------------------------------------------------------------------

def test_a_kept_component_card_joins_the_widgets_page_and_leaves_it(tmp_path, client):
    from ouroboros.contracts.skill_manifest import canonical_skill_name

    assert canonical_skill_name(PINNED_CARDS_SKILL) != PINNED_CARDS_SKILL  # no installed skill can own it
    card = _component_card(tmp_path)
    pinned = client.post(f"/api/cards/{card['card_id']}/pin")
    assert pinned.status_code == 200 and pinned.json()["pinned"] is True and pinned.json()["pinned_at"]
    [tab] = client.get("/api/widgets").json()["ui_tabs"]
    assert tab["key"] == f"_cards:{card['card_id']}" and tab["skill"] == "_cards" and tab["pinned_card"] is True
    assert tab["render"] == {"kind": "declarative", "schema_version": 1, "start": "auto",
                             "components": [ACTION, FORM], "data": {"rows": []}}
    assert tab["revision"] == "1" and client.get(f"/api/cards/{card['card_id']}").json()["pinned"] is True
    assert client.broadcasts[-1] == {"type": "extension_lifecycle", "skill": "_cards", "action": "card_pinned",
                                     "data": {"card_id": card["card_id"]}}
    removed = client.delete(f"/api/cards/{card['card_id']}/pin")
    assert removed.status_code == 200 and removed.json()["pinned"] is False
    assert client.get("/api/widgets").json()["ui_tabs"] == []
    assert client.broadcasts[-1]["action"] == "card_unpinned"
    count = len(client.broadcasts)
    assert client.delete(f"/api/cards/{card['card_id']}/pin").json()["pinned"] is False
    assert len(client.broadcasts) == count  # nothing changed, nothing announced


def test_only_component_cards_can_be_kept_and_pins_are_bounded(tmp_path, client, monkeypatch):
    import ouroboros.card_store as store

    app = _app_card(tmp_path)
    refused = client.post(f"/api/cards/{app['card_id']}/pin")
    assert refused.status_code == 409 and refused.json()["reason_code"] == "card_not_pinnable"
    assert "make an app into a skill" in refused.json()["error"]
    assert client.post("/api/cards/card_0000000000000000/pin").status_code == 404
    monkeypatch.setattr(store, "MAX_PINS", 1)
    first, second = _component_card(tmp_path), _component_card(tmp_path)
    assert client.post(f"/api/cards/{first['card_id']}/pin").status_code == 200
    full = client.post(f"/api/cards/{second['card_id']}/pin")
    assert full.status_code == 409 and full.json()["reason_code"] == "pins_full"
    assert client.post(f"/api/cards/{first['card_id']}/pin").status_code == 200  # re-keeping refreshes, never counts twice


def test_a_list_of_pins_that_was_not_read_keeps_them_and_a_damaged_one_never_locks_the_page(tmp_path, client, monkeypatch):
    first, second = _component_card(tmp_path), _component_card(tmp_path)
    assert client.post(f"/api/cards/{first['card_id']}/pin").status_code == 200
    pins, real = tmp_path / "state" / "pinned_cards.json", Path.read_text
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                      if self == pins else real(self, *a, **k))
        refused = client.post(f"/api/cards/{second['card_id']}/pin")
    assert refused.status_code == 503 and refused.json()["reason_code"] == "pin_write_failed"
    assert [row["card_id"] for row in pinned_cards(tmp_path)] == [first["card_id"]]
    pins.write_text('{"pins": [', encoding="utf-8")
    assert client.post(f"/api/cards/{second['card_id']}/pin").status_code == 200
    assert [row["card_id"] for row in pinned_cards(tmp_path)] == [second["card_id"]]


# --- presses (POST /api/decisions, card: family) -----------------------------------------------

@pytest.fixture
def decide(tmp_path, monkeypatch):
    """The decision app with liveness and the bridge controlled; ``live`` toggles the author."""
    import supervisor.message_bus as mb
    import supervisor.queue as q
    from ouroboros.gateway import task_decision as td

    state = {"live": True}
    frames = []
    bridge = mb.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(mb, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mb, "_BRIDGE", bridge)
    monkeypatch.setattr(td, "request_drive_root", lambda request: tmp_path)
    monkeypatch.setattr(td, "_live_root_task",
                        lambda task_id, **_: ({"id": task_id}, "") if state["live"] else (None, "task_not_live"))
    monkeypatch.setattr(q, "_task_drive_for_task", lambda task, task_id: tmp_path, raising=False)
    client = TestClient(Starlette(routes=[Route("/api/decisions", endpoint=td.api_decision_answer, methods=["POST"])]))

    def post(body):
        return client.post("/api/decisions", json=body)

    post.state, post.frames, post.bridge = state, frames, bridge
    return post


def _mail(tmp_path, task_id="task-1"):
    from ouroboros.owner_mailbox import drain_owner_entries

    return drain_owner_entries(tmp_path, task_id, set())


def test_a_press_reaches_the_live_author_as_card_input_once(tmp_path, decide):
    from ouroboros.owner_mailbox import KIND_CARD_INPUT

    card = _component_card(tmp_path)
    decision_id = f"card:{card['card_id']}:dates"
    response = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id, "values": {"from": "Mon", "to": "Fri"}})
    assert response.status_code == 200, response.text
    assert response.json() == {"ok": True, "decision_id": decision_id, "request_id": "r1", "duplicate": False,
                               "delivery": "delivered", "card_id": card["card_id"], "revision": 1}
    [entry] = _mail(tmp_path)
    assert entry["kind"] == KIND_CARD_INPUT and entry["msg_id"] == f"card_input:{card['card_id']}:r1"
    assert entry["text"].startswith(f"[Card input] The owner pressed «Submit» on your card «Flights» (card {card['card_id']}).")
    assert json.loads(entry["text"].split("Values:\n", 1)[1]) == {"from": "Mon", "to": "Fri"}
    [stored] = load_card(tmp_path, card["card_id"])["submissions"]
    assert stored["delivered"] == "delivered" and stored["label"] == "Submit" and stored["form_title"] == "Dates"
    state = [f for f in decide.frames if f.get("type") == "card_state"][-1]
    assert state["submissions_summary"][0]["delivery"] == "delivered"

    again = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id, "values": {"from": "Sat"}})
    assert again.status_code == 200 and again.json()["duplicate"] is True and again.json()["delivery"] == "delivered"
    assert len(_mail(tmp_path)) == 1
    later = decide({"request_id": "r2", "revision": 1, "decision_id": decision_id, "values": {"from": "Sun"}})
    assert later.status_code == 409 and later.json()["error"] == "card_action_once"
    assert later.json()["winner"] == {"request_id": "r1", "at": later.json()["winner"]["at"], "delivery": "delivered"}
    assert len(load_card(tmp_path, card["card_id"])["submissions"]) == 1


def test_each_press_of_an_ordinary_action_is_its_own_submission(tmp_path, decide):
    card = _component_card(tmp_path)
    for request_id in ("r1", "r2"):
        response = decide({"request_id": request_id, "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
        assert response.status_code == 200 and response.json()["duplicate"] is False
    assert [e["text"].count("«Book it»") for e in _mail(tmp_path)] == [1, 1]
    assert "Values:" not in _mail(tmp_path)[0]["text"]


@pytest.mark.parametrize(("body", "status", "reason"), [
    ({"decision_id": "card:{id}:book", "values": {"x": "1"}}, 400, "values_invalid"),
    ({"decision_id": "card:{id}:dates", "values": {"nope": "1"}}, 400, "values_invalid"),
    ({"decision_id": "card:{id}:dates", "values": {"from": "x" * 4001}}, 400, "values_invalid"),
    ({"decision_id": "card:{id}:dates", "values": {"from": {"nested": 1}}}, 400, "values_invalid"),
    ({"decision_id": "card:{id}:dates", "values": ["Mon"]}, 400, "values_invalid"),
    ({"decision_id": "card:{id}:dates", "option_index": 0}, 400, "unexpected_fields"),
    ({"decision_id": "card:card_0000000000000000:book"}, 404, "card_not_found"),
    ({"decision_id": "card:{id}"}, 400, "malformed_decision_id"),
    ({"decision_id": "card:{id}:book", "revision": "1"}, 400, "revision_required"),
])
def test_a_refused_press_records_nothing(tmp_path, decide, body, status, reason):
    card = _component_card(tmp_path)
    press = {"request_id": "r1", "revision": 1, **body, "decision_id": body["decision_id"].format(id=card["card_id"])}
    response = decide({key: value for key, value in press.items() if value is not None})
    assert response.status_code == status and response.json()["reason_code"] == reason
    assert load_card(tmp_path, card["card_id"])["submissions"] == [] and _mail(tmp_path) == []


def test_form_values_accept_json_scalars(tmp_path, decide):
    card = _component_card(tmp_path)
    response = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                       "values": {"from": 3, "to": None}})
    assert response.status_code == 200
    assert load_card(tmp_path, card["card_id"])["submissions"][0]["values"] == {"from": 3, "to": None}


def test_a_label_that_spells_a_command_is_a_press_also_on_a_card_of_no_task(tmp_path, decide):
    """The label is its author's words: they reach the conversation and Panic's door never hears them."""
    card = write_card(tmp_path, chat_id=1, task_id="", title="Console", fallback_text="Stop", kind="components",
                      body={"components": [{**ACTION, "label": "/panic"}], "data": {}})
    decide.bridge.panic = SimpleNamespace(request=lambda *_a, **_k: pytest.fail("a card's label stopped everything"))
    response = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
    assert response.status_code == 200 and response.json()["delivery"] == "forwarded", response.text
    assert decide.bridge._inbox.get_nowait()["text"] == "/panic"


def test_widget_and_app_cards_have_no_host_drawn_controls(tmp_path, decide):
    app = _app_card(tmp_path)
    response = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{app['card_id']}:book"})
    assert response.status_code == 404 and response.json()["reason_code"] == "action_not_found"


def test_a_press_after_the_author_ended_is_the_owners_message_in_the_cards_chat(tmp_path, decide):
    """The owner's bubble holds their own words (the pressed label, each value), as a Reply to the card."""
    from ouroboros.card_store import publication_address
    from supervisor.card_delivery import send_card

    card = _component_card(tmp_path)
    assert send_card(decide.bridge, card, 1, task_id="task-1", interactive=True) == (True, "ok")
    [shown] = [f for f in decide.frames if f.get("type") == "card"]
    assert publication_address(tmp_path, load_card(tmp_path, card["card_id"])) == shown["row_address"]
    decide.state["live"] = False
    decision_id = f"card:{card['card_id']}:book"
    response = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id})
    assert response.status_code == 200, response.text
    assert response.json()["delivery"] == "forwarded" and _mail(tmp_path) == []
    queued = decide.bridge._inbox.get_nowait()
    assert queued["chat_id"] == 1 and queued["client_message_id"] == f"card_input:{card['card_id']}:r1"
    assert queued["text"] == "Book it", "never the host's [Card input] frame in the owner's voice"
    echo = [f for f in decide.frames if f.get("type") == "chat" and f.get("role") == "user"]
    assert len(echo) == 1 and echo[0]["content"] == "Book it"
    assert echo[0]["reply_to"]["address"] == shown["row_address"] and echo[0]["reply_to"]["role"] == "assistant"
    form = decide({"request_id": "r3", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": {"from": "Mon", "to": 3}})
    assert form.json()["delivery"] == "forwarded"
    assert decide.bridge._inbox.get_nowait()["text"] == "Dates\nfrom: Mon\nto: 3"
    again = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id})
    assert again.json()["duplicate"] is True and again.json()["delivery"] == "forwarded"
    assert decide.bridge._inbox.empty()
    assert load_card(tmp_path, card["card_id"])["submissions"][0]["delivered"] == "forwarded"


def test_held_card_press_recovers_the_first_room_and_row_after_drain_and_republication(tmp_path, decide, monkeypatch):
    from ouroboros import card_store, dialogue_retry as retry
    from ouroboros.store import StoreMigrating
    from ouroboros.utils import json_update_lock
    from supervisor import card_delivery, message_bus
    from tests._dialogue import pin_retry_store as pinned, seed_retry_store as seed

    seed(tmp_path, monkeypatch, "WAL")
    stamp = "2026-12-20T10:00:00.1Z"
    monkeypatch.setattr(card_delivery, "utc_now_iso", lambda: stamp)
    card = _component_card(tmp_path)
    card_id = card["card_id"]
    decision_id = f"card:{card_id}:book"
    decide.state["live"] = False
    with pinned(tmp_path, writer=True):
        assert card_delivery.send_card(decide.bridge, card, 1, task_id="task-1", interactive=True) == (True, "ok")
        # A row with the same timestamp and visible words but a different card id has its own identity.
        assert card_delivery.send_card(decide.bridge, _component_card(tmp_path), 1, task_id="task-1",
                                       interactive=True) == (True, "ok")
    first, unrelated = [f["pending_row"] for f in decide.frames if f.get("type") == "card"]
    assert first != unrelated
    assert card_store.load_card(tmp_path, card_id)["publication_pending"] == first
    body = {"request_id": "r1", "revision": 1, "decision_id": decision_id}
    response = decide(body)
    assert (response.status_code, response.json()["reason_code"]) == (202, "card_publication_unavailable")
    assert decide.bridge._inbox.empty()
    recover = {"request_id": "r1", "decision_id": decision_id, "recover": True}

    def migrating(*args):
        raise StoreMigrating("source slot is being migrated")

    with monkeypatch.context() as patch:
        patch.setattr(retry, "resolve_pending", migrating)
        response = decide(recover)
        assert (response.status_code, response.json()["reason_code"]) == (202, "card_publication_unavailable")
        assert response.json()["duplicate"] and decide.bridge._inbox.empty()

    # The selected card's sidecar is held during the entire drain. Instrument the actual writer so that a forbidden
    # attempt fails immediately instead of waiting 4 seconds (or silently eating the timeout).
    writes = []
    original = card_store.update_json_locked

    def refuse_card_writes(path, mutator, **kwargs):
        if path.name == f"{card_id}.json":
            writes.append(path)
            raise TimeoutError("card sidecar is busy")
        return original(path, mutator, **kwargs)

    with json_update_lock(tmp_path / card_store.CARDS_DIR / f"{card_id}.json"), monkeypatch.context() as patch:
        patch.setattr(card_store, "update_json_locked", refuse_card_writes)
        assert retry.drain() == 2
    assert writes == [] and retry.drain() == 0
    receipts = [f for f in decide.frames if f.get("type") == "chat_row_saved"]
    assert [f["pending_row"] for f in receipts] == [first, unrelated]
    saved = {f["pending_row"]: f["row_address"] for f in receipts}
    assert saved[first] != saved[unrelated]

    # A new publication in another room must not change the accepted press's reply target or its idempotency key.
    monkeypatch.setattr(card_delivery, "utc_now_iso", lambda: "2026-12-20T11:00:01+01:00")
    assert card_delivery.send_card(decide.bridge, card, 2, task_id="task-1", interactive=True) == (True, "ok")
    assert card_store.load_card(tmp_path, card_id)["publication_chat_id"] == 2
    response = decide(recover)
    assert response.status_code == 200 and response.json()["duplicate"] and response.json()["delivery"] == "forwarded"
    queued = decide.bridge._inbox.get_nowait()
    assert queued["chat_id"] == 1 and queued["client_message_id"] == f"card_input:{card_id}:r1"
    accepted = message_bus.accepted_chat_message(tmp_path, 1, queued["client_message_id"])
    assert accepted["reply_to"]["address"] == saved[first]
    assert message_bus.accepted_chat_message(tmp_path, 2, queued["client_message_id"]) is None
    assert decide(recover).json()["delivery"] == "forwarded" and decide.bridge._inbox.empty()


@pytest.mark.parametrize("loss", ["overflow", "restart", "immediate"])
def test_lost_publication_recovers_the_once_form_in_its_saved_room(tmp_path, decide, monkeypatch, loss):
    from ouroboros import card_store, dialogue_retry as retry, dialogue_store, store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.projects_registry import create_project, get_project
    from supervisor import card_delivery, message_bus
    from tests._dialogue import chat_rows, pin_retry_store as pinned, seed_retry_store as seed

    seed(tmp_path, monkeypatch, "WAL")
    project = create_project(tmp_path, "trips")
    room = project["chat_id"]
    other_room = create_project(tmp_path, "elsewhere")["chat_id"]
    before = get_project(tmp_path, project["id"])["visible_revision"]
    first_stamp = "2026-12-20T10:00:00.000001+00:00"
    monkeypatch.setattr(card_delivery, "utc_now_iso", lambda: first_stamp)
    events = []
    monkeypatch.setattr(card_delivery, "publish_event", lambda topic, frame: events.append(topic))
    monkeypatch.setattr(retry, "MAX_ROWS", 0 if loss == "immediate" else 1)
    card = _component_card(tmp_path, chat_id=room)
    card_id = card["card_id"]
    # Before the task ends, this card was shown with no address. The owner uses it after the task ends.
    with pinned(tmp_path, writer=True):
        assert card_delivery.send_card(decide.bridge, card, room, task_id="task-1", interactive=True) == (True, "ok")
        [shown] = [f for f in decide.frames if f["type"] == "card"]
        pending = shown["pending_row"]
        original = load_card(tmp_path, card_id)["publication_rows"][pending]
        assert "row_address" not in shown and retry.resolve_pending(tmp_path, pending) is None
        assert (shown["card"], shown["fallback_text"], shown["chat_id"]) == (original["card"], original["text"], room)
        if loss != "immediate":
            assert retry.held_rows(tmp_path, "chat") == [original]
            if loss == "restart":
                retry.finish()  # exit cannot save the row while this process owns the SQLite writer
                assert retry.snapshot()["lost_at_exit"] == 1
            else:
                retry.retain(tmp_path, "chat", {"chat_id": room, "ts": first_stamp, "direction": "out", "text": "another line"})
                assert retry.snapshot()["evicted"] == 1
        assert not retry.holds_pending(tmp_path, pending)
        decide.state["live"] = False
        press = {"request_id": "lost-dates", "decision_id": f"card:{card_id}:dates"}
        owed = decide({**press, "revision": 1, "values": {"from": "Mon", "to": "Fri"}, "entered": ["from"]})
        assert (owed.status_code, owed.json()["reason_code"]) == (202, "card_publication_unavailable")
        assert decide.bridge._inbox.empty()
    if loss == "restart":
        store.close_connections()  # reopen the same data without the process's retry custody

    # Even a newer published copy in another room cannot change the accepted request's revision or target.
    newer = write_card(tmp_path, chat_id=room, task_id="task-2", title="Later dates", fallback_text="July only",
                       kind="components", body={"components": [FORM]}, replace=card_id)
    stale = decide({**press, "request_id": "stale", "revision": 1})
    assert stale.status_code == 409 and stale.json()["reason_code"] == "card_stale"
    monkeypatch.setattr(card_delivery, "utc_now_iso", lambda: "2026-12-20T10:00:01+00:00")
    assert card_delivery.send_card(decide.bridge, newer, other_room, task_id="task-2", interactive=True) == (True, "ok")
    assert retry.resolve_pending(tmp_path, pending) is None
    recover = {**press, "recover": True}

    # In the restart case, also lose the press sidecar's delivery mark *after* named ingress accepts it.
    def lose_mark(*args, **kwargs):
        raise OSError("card delivery mark unavailable after named ingress")

    with monkeypatch.context() as fault:
        if loss == "restart":
            fault.setattr(card_store, "mark_delivery", lose_mark)
        outcome = decide(recover)
    assert outcome.status_code == (202 if loss == "restart" else 200), outcome.text
    queued = decide.bridge._inbox.get_nowait()
    assert queued["chat_id"] == room and queued["text"] == "Dates\nfrom: Mon\nto: Fri"
    accepted = message_bus.accepted_chat_message(tmp_path, room, queued["client_message_id"])
    assert message_bus.accepted_chat_message(tmp_path, other_room, queued["client_message_id"]) is None
    saved = retry.resolve_pending(tmp_path, pending)
    assert saved is not None and saved.row == original
    for marker in (dialogue_store.APPEARANCES_MARK, dialogue_store.APPEARANCES_COVERED):
        assert dialogue_store.meta(tmp_path, marker) >= saved.seq + saved.length
    address = row_address(saved.row)
    assert accepted["reply_to"]["address"] == format_address(address)
    assert accepted["reply_to"]["row_sha256"] == address["row_sha256"]
    assert accepted["card_press"]["task_id"] == "task-1"
    snapshot = accepted["card_press"]["submission"]
    assert (snapshot["revision"], snapshot["entered"]) == (1, ["from"])
    [receipt] = [f for f in decide.frames if f.get("pending_row") == pending and f["type"] == "chat_row_saved"]
    assert receipt["row_address"] == format_address(address) and receipt["chat_id"] == room
    [replayed] = [row for row in chat_rows(tmp_path) if row.get("type") == "card" and row["chat_id"] == room]
    assert replayed == original and get_project(tmp_path, project["id"])["visible_revision"] == before + 1

    # The original writer's delayed exact bytes, through the regular drain, still name the one restored row.
    monkeypatch.setattr(retry, "MAX_ROWS", 2)
    retry.retain(tmp_path, "chat", original, feed=True, appearances=[])
    retry.drain()
    assert retry.resolve_pending(tmp_path, pending).seq == saved.seq
    assert [row for row in chat_rows(tmp_path) if row.get("type") == "card" and row["chat_id"] == room] == [original]
    assert get_project(tmp_path, project["id"])["visible_revision"] == before + 1
    assert len([f for f in decide.frames if f["type"] == "card"]) == 2 and len(events) == 4
    final = decide(recover)
    assert final.status_code == 200 and final.json()["duplicate"] and final.json()["delivery"] == "forwarded"
    assert decide.bridge._inbox.empty() and _mail(tmp_path) == []


def test_a_changed_publication_snapshot_does_not_supply_a_reply_address(tmp_path, decide, monkeypatch):
    from ouroboros import card_store, dialogue_retry as retry
    from ouroboros.utils import update_json_locked
    from supervisor.card_delivery import send_card
    from tests._dialogue import chat_rows, pin_retry_store as pinned, seed_retry_store as seed

    seed(tmp_path, monkeypatch, "WAL")
    monkeypatch.setattr(retry, "MAX_ROWS", 0)
    card = _component_card(tmp_path)
    with pinned(tmp_path, writer=True):
        assert send_card(decide.bridge, card, 1, task_id="task-1", interactive=True) == (True, "ok")
    card_id = card["card_id"]
    pending = load_card(tmp_path, card_id)["publication_pending"]

    def replace_text(record):
        record["publication_rows"][pending]["text"] = "Different words under the old name"
        return record

    update_json_locked(tmp_path / card_store.CARDS_DIR / f"{card_id}.json", replace_text)
    decide.state["live"] = False
    response = decide({"request_id": "changed", "revision": 1, "decision_id": f"card:{card_id}:dates"})
    assert (response.status_code, response.json()["reason_code"]) == (202, "card_publication_unavailable")
    assert retry.resolve_pending(tmp_path, pending) is None
    assert [row["text"] for row in chat_rows(tmp_path)] == ["seed"] and decide.bridge._inbox.empty()


def test_delayed_primary_card_append_coalesces_with_press_recovery(tmp_path, decide, monkeypatch):
    from ouroboros import dialogue_store
    from supervisor import card_delivery, message_bus
    from tests._dialogue import chat_rows

    card = _component_card(tmp_path)
    card_id = card["card_id"]
    first, second = "2026-12-20T10:00:00Z", "2026-12-20T10:00:01Z"
    monkeypatch.setattr(card_delivery, "utc_now_iso", lambda: first)
    assert card_delivery.send_card(decide.bridge, card, 1, task_id="task-1", interactive=True) == (True, "ok")
    decide.state["live"] = False
    monkeypatch.setattr(card_delivery, "utc_now_iso", lambda: second)
    quiet_append = dialogue_store.append_quietly

    def late_primary(root, stream, row, **kwargs):
        # The second publication bound its row, but the owner can still press on the already open card.
        response = decide({"request_id": "race", "decision_id": f"card:{card_id}:book", "revision": 1})
        assert response.status_code == 200 and response.json()["delivery"] == "forwarded", response.text
        return quiet_append(root, stream, row, **kwargs)

    monkeypatch.setattr(dialogue_store, "append_quietly", late_primary)
    assert card_delivery.send_card(decide.bridge, card, 1, task_id="task-1", interactive=True) == (True, "ok")
    assert [row["ts"] for row in chat_rows(tmp_path) if row.get("type") == "card"] == [first, second]
    queued = decide.bridge._inbox.get_nowait()
    accepted = message_bus.accepted_chat_message(tmp_path, 1, queued["client_message_id"])
    [shown] = [frame for frame in decide.frames if frame["type"] == "card" and frame["ts"] == second]
    assert accepted["reply_to"]["address"] == shown["row_address"] and decide.bridge._inbox.empty()


def test_a_kept_copy_cannot_press_a_replaced_card_but_a_recorded_press_still_retries(tmp_path, decide):
    card = _component_card(tmp_path)
    decide.state["live"] = False
    owed = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
    assert owed.status_code == 200
    write_card(tmp_path, chat_id=1, task_id="task-2", title="Flights (new)", fallback_text="C or D", kind="components",
               body={"components": [{"type": "action", "label": "Book C", "submit": {"id": "book"}}]},
               replace=card["card_id"])
    stale = decide({"request_id": "r2", "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
    assert stale.status_code == 409 and stale.json()["reason_code"] == "card_stale" and stale.json()["revision"] == 2
    assert [row["request_id"] for row in load_card(tmp_path, card["card_id"])["submissions"]] == ["r1"]
    fresh = decide({"request_id": "r3", "revision": 2, "decision_id": f"card:{card['card_id']}:book"})
    assert fresh.status_code == 200 and load_card(tmp_path, card["card_id"])["submissions"][-1]["label"] == "Book C"
    again = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
    assert again.status_code == 200 and again.json()["duplicate"] is True, "a recorded press answers whatever the card became"


def test_an_owed_press_retried_after_a_replace_reaches_the_author_it_was_pressed_for(tmp_path, decide):
    card = _component_card(tmp_path, chat_id=-7)  # a machine chat: the press stays owed while its author is gone
    decide.state["live"] = False
    owed = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:dates", "values": {"from": "Mon"}})
    assert owed.status_code == 202 and owed.json()["delivery"] == "owed"
    write_card(tmp_path, chat_id=-7, task_id="task-2", title="New task card", fallback_text="C", kind="components",
               body={"components": [{"type": "action", "label": "Other", "submit": {"id": "other"}}]},
               replace=card["card_id"])
    again = decide({"request_id": "r2", "revision": 2, "decision_id": f"card:{card['card_id']}:other"})
    assert again.status_code == 202, "a press of the new card is the new author's"
    decide.state["live"] = True
    retried = decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:dates"})
    assert retried.status_code == 200 and retried.json()["duplicate"] is True and retried.json()["delivery"] == "delivered"
    [entry] = _mail(tmp_path, "task-1")
    assert "«Submit» on your card «Flights»" in entry["text"] and "Form: Dates." in entry["text"]
    assert json.loads(entry["text"].split("Values:\n", 1)[1]) == {"from": "Mon"}
    assert _mail(tmp_path, "task-2") == []


def test_a_once_press_that_lost_to_an_owed_winner_says_so(tmp_path, decide):
    card = _component_card(tmp_path, chat_id=-7)
    decide.state["live"] = False
    assert decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:dates"}).status_code == 202
    later = decide({"request_id": "r2", "revision": 1, "decision_id": f"card:{card['card_id']}:dates"})
    assert later.status_code == 409 and later.json()["winner"]["delivery"] == "owed"
    assert later.json()["winner"]["request_id"] == "r1"


def test_once_loser_can_distinguish_a_pinned_winner_from_an_ordinary_retry(tmp_path, decide):
    from ouroboros.card_store import pin_mailbox_delivery, record_submission

    card_id = _component_card(tmp_path)["card_id"]
    record_submission(tmp_path, card_id, request_id="first", action_id="dates", label="Submit",
                      revision=1, values={"from": "Mon"}, once=True)
    assert pin_mailbox_delivery(tmp_path, card_id, "first", recipient="task-1", drive=tmp_path)
    later = decide({"request_id": "second", "revision": 1, "decision_id": f"card:{card_id}:dates"})
    assert later.status_code == 409
    winner = later.json()["winner"]
    assert winner == {"request_id": "first", "at": winner["at"], "delivery": "owed",
                      "reason_code": "mailbox_write_unconfirmed"}
    assert not _mail(tmp_path)


def test_the_summary_names_each_press_by_its_request(tmp_path, decide):
    from ouroboros.card_store import submissions_summary

    card = _component_card(tmp_path, chat_id=-7)
    decide.state["live"] = False
    assert decide({"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": {"from": "Mon"}}).status_code == 202
    [entry] = submissions_summary(load_card(tmp_path, card["card_id"]))
    assert entry == {"action_id": "dates", "label": "Submit", "at": entry["at"], "delivery": "owed", "request_id": "r1"}


def test_an_undeliverable_press_stays_owed_and_a_retry_delivers_it(tmp_path, decide):
    card = _component_card(tmp_path, chat_id=-7)  # a machine chat: no owner turn to start there
    decide.state["live"] = False
    decision_id = f"card:{card['card_id']}:book"
    owed = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id})
    assert owed.status_code == 202 and owed.json()["delivery"] == "owed"
    assert owed.json()["reason_code"] == "card_chat_unanswerable"
    decide.state["live"] = True
    retried = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id})
    assert retried.status_code == 200 and retried.json() | {"duplicate": True} == retried.json()
    assert retried.json()["delivery"] == "delivered" and len(_mail(tmp_path)) == 1


@pytest.mark.parametrize("pause", ["owner_hold", "queued"])
def test_a_paused_authors_press_waits_in_its_mailbox_until_it_reads_it(tmp_path, monkeypatch, pause):
    """Like an answer: a living author that reads no mail now keeps the press (no turn of its own, the hold
    stays), the card says the task reads it when it continues, and its read ends that wait live."""
    import queue
    from types import SimpleNamespace

    from ouroboros.card_store import submissions_summary
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from supervisor.events_runtime_controls import _handle_owner_message_injected
    from tests.test_question_answer_routing import runtime
    from tests.test_quiz_answer import _post
    from tests.test_quiz_late_answer import _inbox

    app, bridge, q, task = runtime(tmp_path, monkeypatch)
    card = _component_card(tmp_path, task_id="asker")
    press = {"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:book"}
    if pause == "queued":
        q.PENDING.append(q.RUNNING.pop("asker")["task"])
    else:
        task["_owner_hold"] = True
    response = _post(app, press)
    assert response.status_code == 200, response.text
    assert (response.json()["delivery"], response.json()["reason_code"]) == ("delivered", "awaiting_recipient_read")
    assert _inbox(bridge) == [] and task.get("_owner_hold") is (True if pause == "owner_hold" else None)
    assert submissions_summary(load_card(tmp_path, card["card_id"]))[0]["reason_code"] == "awaiting_recipient_read"
    assert _post(app, press).json()["reason_code"] == "awaiting_recipient_read", "a retry still says it waits"

    task.pop("_owner_hold", None)
    if pause == "queued":
        q.RUNNING["asker"] = {"task": q.PENDING.pop()}
    events = queue.Queue()
    ctx = SimpleNamespace(task_id="asker", task_metadata={}, drive_root=tmp_path, budget_drive_root=tmp_path)
    _drain_incoming_messages([], queue.Queue(), tmp_path, "asker", events, set(), owner_ctx=ctx)
    [pressed] = ctx._owner_directives
    assert (pressed["source"], pressed["content"]) == ("owner_press", "Book it")
    assert pressed["reply_to"]["card_id"] == card["card_id"]
    [read] = [event for event in list(events.queue) if event.get("card_ack")]
    assert "reason_code" not in submissions_summary(load_card(tmp_path, card["card_id"]))[0]
    frames = []
    bridge._broadcast_fn = frames.append
    _handle_owner_message_injected(read, SimpleNamespace(DRIVE_ROOT=tmp_path, bridge=bridge))
    [state] = [frame for frame in frames if frame.get("type") == "card_state"]
    assert state["submissions_summary"][0]["delivery"] == "delivered" and "reason_code" not in state["submissions_summary"][0]
    assert "reason_code" not in _post(app, press).json()
    # A press while its author reads mail has no wait. Its read can settle a racing delivery marker too.
    reading = _post(app, {**press, "request_id": "r2"})
    assert reading.status_code == 200 and "reason_code" not in reading.json()
    assert _mail(tmp_path, "asker")[-1]["card_delivery"]["request_id"] == "r2"


@pytest.mark.parametrize("hold", ["", "restart_hold", "owner_pause"])
def test_a_sleeping_authors_press_wakes_it_only_when_unheld(tmp_path, monkeypatch, hold):
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_question_answer_routing import sleeping_asker
    from tests.test_quiz_answer import _post
    from tests.test_quiz_late_answer import _inbox

    app, bridge, q = sleeping_asker(tmp_path, monkeypatch, hold)
    card = _component_card(tmp_path, task_id="asker")
    response = _post(app, {"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
    assert response.status_code == 200 and response.json()["delivery"] == "delivered", response.text
    assert [entry["msg_id"] for entry in _mail(tmp_path, "asker")] == [f"card_input:{card['card_id']}:r1"]
    assert _inbox(bridge) == [], "never a turn of its own"
    woke = [outcome for outcome in wake_ready_sleepers(q) if outcome.get("ok")]
    # An unheld sleeper reads its mail and wakes for it; a held one keeps the press and says it waits.
    assert bool(woke) is (hold == "")
    assert response.json().get("reason_code", "") == ("" if hold == "" else "awaiting_recipient_read")


def test_a_read_before_the_wait_is_recorded_never_brings_the_wait_back(tmp_path, monkeypatch):
    """It continued and read the press before the press's delivery was recorded: answer and record say Sent."""
    from ouroboros.card_store import acknowledge_press, submissions_summary
    from ouroboros.gateway import card_decision
    from tests.test_question_answer_routing import runtime
    from tests.test_quiz_answer import _post

    app, _bridge, _q, task = runtime(tmp_path, monkeypatch)
    task["_owner_hold"] = True
    card = _component_card(tmp_path, task_id="asker")
    deliver = card_decision._deliver

    def read_at_once(drive_root, record, submission, source):
        outcome = deliver(drive_root, record, submission, source)
        acknowledge_press(drive_root, record["card_id"], submission["request_id"])
        return outcome

    monkeypatch.setattr(card_decision, "_deliver", read_at_once)
    response = _post(app, {"request_id": "r1", "revision": 1, "decision_id": f"card:{card['card_id']}:book"})
    assert response.status_code == 200 and response.json()["delivery"] == "delivered", response.text
    assert "reason_code" not in response.json()
    assert "reason_code" not in submissions_summary(load_card(tmp_path, card["card_id"]))[0]


def test_concurrent_recovery_cannot_forward_between_mailbox_write_and_card_delivery_mark(tmp_path, monkeypatch, decide):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ouroboros import card_store

    card = _component_card(tmp_path)
    decision_id = f"card:{card['card_id']}:book"
    press = {"request_id": "r1", "revision": 1, "decision_id": decision_id}
    at_mark, release = Event(), Event()
    mark = card_store.mark_delivery

    def wait_for_recovery(*args, **kwargs):
        if args[3] == "delivered":
            at_mark.set()
            assert release.wait(15)
        return mark(*args, **kwargs)

    monkeypatch.setattr(card_store, "mark_delivery", wait_for_recovery)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(decide, press)
        try:
            assert at_mark.wait(15)
            decide.state["live"] = False
            reply = decide({"decision_id": decision_id, "request_id": "r1", "recover": True})
            assert reply.status_code == 202 and reply.json()["delivery"] == "owed"
            assert "mailbox_target" not in reply.json() and str(tmp_path) not in reply.text
            [entry] = card_store.submissions_summary(load_card(tmp_path, card["card_id"]))
            assert set(entry) == {"action_id", "label", "at", "delivery", "request_id", "reason_code"}
            assert decide.bridge._inbox.empty() and len(_mail(tmp_path)) == 1
        finally:
            release.set()
        assert first.result(timeout=15).json()["delivery"] == "delivered"
    assert decide({"decision_id": decision_id, "request_id": "r1", "recover": True}).json()["delivery"] == "delivered"
    assert decide.bridge._inbox.empty() and len(_mail(tmp_path)) == 1


# --- the card_input mailbox kind ---------------------------------------------------------------

def test_card_input_is_owner_input_for_the_drain_the_wake_and_custody(tmp_path):
    import queue

    from types import SimpleNamespace

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_CARD_INPUT, write_owner_message
    from ouroboros.owner_wait import classify_wake
    from ouroboros.task_custody import owner_mail_rows, unread_mail_rows

    frame = "[Card input] The owner pressed «Book it» on your card «Flights» (card card_0123456789abcdef)."
    assert write_owner_message(tmp_path, frame, "task-1", msg_id="card_input:c:r1", kind=KIND_CARD_INPUT)
    assert classify_wake([{"kind": KIND_CARD_INPUT}], "") == "owner_text"
    assert classify_wake([{"kind": "hurry"}], "") == "hurry"  # the other direction: a control is not owner text
    assert len(owner_mail_rows(tmp_path, "task-1")[0]) == 1 and len(unread_mail_rows(tmp_path, "task-1")[0]) == 1
    messages = []
    ctx = SimpleNamespace()
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "task-1", None, set(), owner_ctx=ctx)
    assert any(frame in str(message.get("content")) for message in messages)
    assert ctx._owner_directives[-1]["source"] == "owner_card_input"  # a legacy input with no recoverable submission
    from ouroboros.loop_messages import owner_input_revision
    from ouroboros.owner_words import owner_words_contain
    assert owner_input_revision(ctx) == 1 and not owner_words_contain(ctx, "Book it")


@pytest.mark.parametrize("action, values", [("book", None), ("dates", {"from": "  moonrise  "})])
def test_the_living_card_drain_records_the_choice_or_supplied_values(tmp_path, decide, action, values):
    import queue
    from types import SimpleNamespace
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.loop_messages import owner_input_revision, owner_reply_owed
    from ouroboros.owner_words import cited_owner_basis, owner_words_contain
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources

    card = _component_card(tmp_path)
    response = decide({"request_id": "moon-press", "revision": 1, "decision_id": f"card:{card['card_id']}:{action}",
                       **({"values": values} if values is not None else {})})
    assert response.json()["delivery"] == "delivered"
    ctx = SimpleNamespace(task_id="task-1", drive_root=tmp_path)
    messages = []
    # A reviewer or a child can read this mailbox before the serving loop acknowledges the entry.
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from ouroboros.owner_words import task_owner_words
    [entry] = _mail(tmp_path, ctx.task_id)
    [unread] = _accept_owner_directives(SimpleNamespace(), tmp_path, ctx.task_id)
    field, _ = task_owner_words(tmp_path, ctx.task_id, task={})
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
    [row] = ctx._owner_directives
    label = "Book it" if values is None else "Dates"
    assert label in messages[0]["content"] and owner_input_revision(ctx) == 1 and owner_reply_owed(ctx)
    assert not owner_words_contain(ctx, label) and not owner_words_contain(ctx, "Card input")
    assert row["source"] == ("owner_press" if values is None else "owner_card_input")
    if values:
        assert "was typed is not recorded" in row["content"] and values["from"] not in row["content"]
        assert not owner_words_contain(ctx, values["from"])
        assert cited_owner_basis(ctx, values["from"])[0] is None
    else:
        assert cited_owner_basis(ctx, label)[0]["source"] == "owner_press"
    sources = owner_sources(tmp_path, {"origin_message_text": "Open the chart", "origin_message_ref": {}}, ctx.task_id)
    recovered = owner_corpus_rows(sources)[-1]
    assert (recovered["content"], recovered["source"]) == (row["content"], row["source"])

    # A pre-snapshot mailbox can resolve the stored submission. A pre-fix capture of its exact frame
    # is the same addressed input. Different bytes at that identity still refuse Continue.
    from ouroboros.answer_facts import living_card_input
    legacy = dict(entry)
    legacy.pop("card_press")
    assert living_card_input(legacy, tmp_path)["content"] == row["content"]
    saved = {"source": "owner_mailbox", "content": entry["text"], "msg_id": entry["msg_id"]}
    prior = {"origin_message_text": "Open the chart", "origin_message_ref": {},
             "review_evidence": {"task_inputs": {"owner_requirements_and_decisions": [saved]}}}
    assert not owner_sources(tmp_path, prior, ctx.task_id)["gaps"]
    saved["content"] += " Different frame."
    assert "owner_message_identity_conflict" in owner_sources(tmp_path, prior, ctx.task_id)["gaps"]
    assert (unread["source"], unread["content"], unread["reply_to"]) == (row["source"], row["content"], row["reply_to"])
    assert field[0]["source"] == row["source"] and label in field[1]["text"]
    if values:
        assert field[0]["text"] == row["content"]
        assert field[0]["answer_input"]["submitted_values"] == values
        assert "entered_fields" not in field[0]["answer_input"]
    else:
        assert "pressed" in field[0]["text"]
    from ouroboros.owner_words import safety_sources
    from ouroboros.safety_evidence import with_author
    if values:
        for item in (row, unread, recovered):
            assert item["reply_to"]["submitted_values"] == values
            assert item["reply_to"]["address"] == row["reply_to"]["address"]
            assert "entered_fields" not in item["reply_to"] and "mail_kind" not in item
        [rendered] = [with_author(item, {}) for item in safety_sources(ctx)]
        assert "the owner's own wording is not established" in rendered["author"]
        assert rendered["content"] == row["content"] and rendered["reply_to"] == row["reply_to"]
        assert "note" not in rendered["reply_to"]
    else:
        assert "mail_kind" not in row and "mail_kind" not in unread


@pytest.mark.parametrize("action, values", [("book", None), ("dates", {"from": "  after moonrise  "})])
def test_forwarded_card_keeps_its_bubble_and_opens_a_typed_head(tmp_path, decide, action, values):
    from types import SimpleNamespace
    from ouroboros.answer_facts import row_source
    from ouroboros.dialogue_provenance import quote_words
    from ouroboros.loop_messages import _initialize_owner_directives, owner_input_revision, owner_reply_owed
    from ouroboros.owner_words import carried_owner_corpus, owner_words_contain
    from supervisor.message_ingress import accepted_chat_message

    card = _component_card(tmp_path)
    decide.state["live"] = False
    response = decide({"request_id": "eclipse", "revision": 1, "decision_id": f"card:{card['card_id']}:{action}",
                       **({"values": values} if values else {})})
    assert response.json()["delivery"] == "forwarded"
    queued = decide.bridge._inbox.get_nowait()
    bubble = "Dates\nfrom: " + values["from"] if values else "Book it"
    assert queued["text"] == bubble
    row = accepted_chat_message(tmp_path, 1, queued["client_message_id"])
    assert row["text"] == bubble
    source = "owner_card_input" if values else "owner_press"
    assert row_source(row, "owner_mailbox") == source
    assert quote_words(row) == ""
    metadata = {**queued["task_metadata"], "origin_message_ref": {"chat_id": 1, "client_message_id": queued["client_message_id"]},
                "origin_message_text": bubble}
    ctx = SimpleNamespace(task_metadata=metadata, drive_root=tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": "[Card input]"}])
    assert owner_input_revision(ctx) == 1 and owner_reply_owed(ctx)
    [opening] = carried_owner_corpus(ctx, bubble)
    assert opening["source"] == source
    if values:
        assert "was typed is not recorded" in opening["content"] and values["from"] not in opening["content"]
        assert opening["reply_to"]["submitted_values"] == values
        assert "entered_fields" not in opening["reply_to"] and not owner_words_contain(ctx, values["from"])
        from ouroboros.dialogue_provenance import dialogue_text, render_row_text

        history = render_row_text(row, root=tmp_path)
        assert dialogue_text(row, root=tmp_path) == history
        data_line = (f"[Host record: submitted fields (JSON): {json.dumps(values, ensure_ascii=False)}"
                     "; independently entered fields: not recorded]")
        assert history.splitlines()[:2] == [opening["content"], data_line]
    else:
        assert opening["content"] == "Book it"
    assert not owner_words_contain(ctx, "Dates" if values else "Book it")

    from ouroboros.owner_words import task_owner_words
    from ouroboros.project_dialogue import build_owner_message_ref
    reference = build_owner_message_ref(chat_id=1, client_message_id=row["client_message_id"], ts=row["ts"], text=bubble)
    field, _ = task_owner_words(tmp_path, "observatory", task={"origin_message_ref": reference, "origin_message_text": bubble})
    assert field[0]["source"] == source
    if values:
        assert field[0]["text"] == opening["content"]
        assert field[0]["answer_input"]["submitted_values"] == values
        assert "entered_fields" not in field[0]["answer_input"]
    else:
        assert "pressed" in field[0]["text"]
    assert field[1]["ref"] == opening["reply_to"]["address"]

    # The original card reference on older rows has no submitted values by value. The source store still has them.
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_relay import inject_relay, owner_quote, write_relay
    old = {**row, "card_press": {k: v for k, v in row["card_press"].items() if k != "submission"}}
    quote = owner_quote(tmp_path, old)
    assert (quote["input_source"], quote["text"]) == (source, opening["content"])
    frames = []
    reader = SimpleNamespace(task_id="lunar-reader", drive_root=tmp_path)
    relay, created = write_relay(tmp_path, reader.task_id, relay_id="lunar-mail", chat_id=1, quotes=[quote],
                                 teller_task_id="lunar-courier", note="The submission")
    assert created
    inject_relay(reader, relay, frames)
    assert reader._owner_directives[0]["content"] == opening["content"]
    assert opening["reply_to"]["text"] in frames[0]["content"] and opening["content"] in frames[0]["content"]
    if not values:
        assert "Owner card press" in frames[0]["content"]
    recovered = owner_sources(tmp_path, {"origin_message_text": "Read the chart", "origin_message_ref": {}}, reader.task_id)
    later = owner_corpus_rows(recovered)[-1]
    assert (later["source"], later["content"], later["reply_to"]) == (source, opening["content"], opening["reply_to"])
    from ouroboros.owner_words import FIELD, safety_sources
    from ouroboros.safety_evidence import with_author
    if values:
        assert "mail_kind" not in ctx._owner_directives[0] and "mail_kind" not in opening
        [opened_rendered] = [with_author(item, metadata) for item in safety_sources(ctx)]
        assert "the owner's own wording is not established" in opened_rendered["author"]
        assert opened_rendered["content"] == opening["content"]
        assert opened_rendered["reply_to"]["submitted_values"] == values
        assert "entered_fields" not in opened_rendered["reply_to"]
        assert "later" not in opened_rendered["author"]
        assert all("mail_kind" not in item for item in field)
        helper = SimpleNamespace(task_id="field-helper", task_metadata={FIELD: field}, drive_root=tmp_path, _owner_directives=[])
        [from_field] = [with_author(item, helper.task_metadata) for item in safety_sources(helper)]
        assert "mail_kind" not in from_field
        assert from_field["source"] == "owner_card_input" and from_field["carried"] is True
        assert "the owner's own wording is not established" in from_field["author"]
        assert from_field["reply_to"]["submitted_values"] == values
        assert "entered_fields" not in from_field["reply_to"]
        import queue
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.owner_mailbox import KIND_OWNER_TEXT, write_owner_message
        steered = SimpleNamespace(task_id="steered-desk", task_metadata={}, drive_root=tmp_path)
        assert write_owner_message(tmp_path, bubble, steered.task_id, msg_id="steer-card-1",
                                   kind=KIND_OWNER_TEXT, card_press=queued["task_metadata"]["card_press"])
        _drain_incoming_messages([], queue.Queue(), tmp_path, steered.task_id, None, set(), owner_ctx=steered)
        [steered_row] = steered._owner_directives
        assert steered_row["msg_id"] == "steer-card-1" and "mail_kind" not in steered_row
        [steered_rendered] = [with_author(item, {}) for item in safety_sources(steered)]
        assert steered_rendered["source"] == "owner_card_input"
        assert steered_rendered["author"] == opened_rendered["author"]
        assert steered_rendered["content"] == opening["content"]
        assert steered_rendered["reply_to"]["submitted_values"] == values
        assert "entered_fields" not in steered_rendered["reply_to"]


def test_continue_normalizes_only_the_exact_forwarded_form_bubble(tmp_path, decide, monkeypatch):
    import sys

    # This API witness runs on its own, with the Continue suite unavailable.
    monkeypatch.setitem(sys.modules, "tests.test_owner_continue", None)
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    card = _component_card(tmp_path)
    decide.state["live"] = False
    values = {"from": "  first date  ", "to": "  last date  "}
    assert decide({"request_id": "fern-form", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": values}).json()["delivery"] == "forwarded"
    queued = decide.bridge._inbox.get_nowait()
    ref = dict(queued["task_metadata"]["card_press"])
    ref.pop("submission")
    bubble = queued["text"].strip()
    assert write_owner_message(tmp_path, bubble, "fern-reader", msg_id="fern-forward", card_press=ref)
    _, _, workers = _install_queue(tmp_path, monkeypatch)
    def interrupt(capture):
        _interrupted(tmp_path, task_id="fern-reader", review_evidence={"task_inputs": {
            "owner_requirements_and_decisions": [{"source": "owner_mailbox", "content": capture, "msg_id": "fern-forward"}]}})
    interrupt(bubble + " changed")
    refused = admit_continuation("fern-reader", action_nonce=NONCE)
    assert refused["gaps"] == ["owner_message_identity_conflict"] and not workers.PENDING
    interrupt(bubble)
    accepted = admit_continuation("fern-reader", action_nonce=NONCE)
    assert accepted.get("ok"), accepted
    [successor] = workers.PENDING
    [form] = [r for r in successor["metadata"]["owner_corpus"] if r.get("msg_id") == "fern-forward"]
    assert form["source"] == "owner_card_input" and "was typed is not recorded" in form["content"]
    assert form["reply_to"]["card_id"] == card["card_id"]
    assert form["reply_to"]["submitted_values"] == values
    assert "entered_fields" not in form["reply_to"] and "mail_kind" not in form


@pytest.mark.parametrize("component, caption, heading, bubble", [
    ({"type": "form", "title": "Cedar dates", "fields": [{"name": "from"}]}, "Submit", "Cedar dates", "Cedar dates"),
    ({"type": "form", "label": "Cedar dates", "submit_label": "  File dates  ", "fields": [{"name": "from"}]},
     "  File dates  ", "Cedar dates", "  File dates  "),
    ({"type": "action", "label": "  Choose the cedar route  "}, "  Choose the cedar route  ", "", "  Choose the cedar route  "),
])
def test_only_the_complete_drawn_caption_proves_a_wordless_press(tmp_path, decide, component, caption, heading, bubble):
    from types import SimpleNamespace

    from ouroboros.card_store import load_card, write_card
    from ouroboros.loop_messages import _initialize_owner_directives, owner_input_revision
    from ouroboros.owner_words import cited_owner_basis, owner_words_contain

    card = write_card(tmp_path, chat_id=1, task_id="cedar-desk", title="Cedar options", fallback_text="Choose",
                      kind="components", body={"components": [{**component, "submit": {"id": "cedar"}}]})
    decide.state["live"] = False
    assert decide({"request_id": "cedar-choice", "revision": 1, "decision_id": f"card:{card['card_id']}:cedar"}).json()["delivery"] == "forwarded"
    event = decide.bridge._inbox.get_nowait()
    assert event["text"] == bubble
    [stored] = load_card(tmp_path, card["card_id"])["submissions"]
    assert stored["label"] == caption
    meta = {**event["task_metadata"], "origin_message_ref": {"chat_id": 1, "client_message_id": event["client_message_id"]},
            "origin_message_text": bubble}
    ctx = SimpleNamespace(task_metadata=meta, drive_root=tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": bubble}])
    [act] = ctx._owner_directives
    assert owner_input_revision(ctx) == 1 and act["reply_to"]["pressed_label"] == caption
    if heading:
        assert heading in act["reply_to"]["text"] and not cited_owner_basis(ctx, heading)[0]
    assert not owner_words_contain(ctx, caption)
    if heading:
        assert act["source"] == "owner_card_input" and act["reply_to"]["submitted_values"] == {}
        assert "entered" not in stored and "entered_fields" not in act["reply_to"]
        assert "was typed is not recorded" in act["content"] and "wrote no words" not in act["content"]
        assert cited_owner_basis(ctx, caption)[0] is None
    else:
        assert act["source"] == "owner_press"
        assert cited_owner_basis(ctx, caption)[0]["source"] == "owner_press"
    assert cited_owner_basis(ctx, caption.strip()[1:])[0] is None


def test_form_fields_keep_their_word_boundaries_in_the_corpus_and_its_copies(tmp_path, decide):
    import queue
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives, owner_input_revision
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_words import carried_owner_corpus, cited_owner_basis, owner_words_contain

    card = _component_card(tmp_path)
    values = {"from": "  at\nmoonrise", "to": "sunset  "}
    assert decide({"request_id": "elm-fields", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": values}).json()["delivery"] == "delivered"
    ctx = SimpleNamespace(task_id="task-1", drive_root=tmp_path)
    _drain_incoming_messages([], queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
    assert owner_input_revision(ctx) == 1
    [original] = ctx._owner_directives
    assert "was typed is not recorded" in original["content"]

    def check(focus):
        [form] = [row for row in focus._owner_directives
                  if (row.get("reply_to") or {}).get("card_id") == card["card_id"]]
        assert form["source"] == "owner_card_input"
        assert form["reply_to"]["address"] == original["reply_to"]["address"]
        assert form["reply_to"]["submitted_values"] == values
        assert "entered_fields" not in form["reply_to"]
        for text in (*values.values(), "moonrise\nsunset"):
            assert not owner_words_contain(focus, text) and cited_owner_basis(focus, text)[0] is None
    check(ctx)
    from ouroboros.owner_relay import _rows_to_carry, inject_relay, write_relay
    [(_, _, quote, *_rest)] = _rows_to_carry(ctx, tmp_path)
    entry, created = write_relay(tmp_path, "elm-reader", relay_id="elm-fields", note="Read the dates",
                                 quotes=[quote], teller_task_id=ctx.task_id, chat_id=1)
    assert created
    receiver = SimpleNamespace(task_id="elm-reader", drive_root=tmp_path)
    inject_relay(receiver, entry, [])
    check(receiver)
    recovered = owner_corpus_rows(owner_sources(tmp_path, {"origin_message_text": "Read the dates"}, ctx.task_id))
    assert any(row.get("msg_id") == original["msg_id"] for row in recovered)
    for rows in (recovered, carried_owner_corpus(ctx)):
        seed = SimpleNamespace(task_metadata={"objective_author": {"kind": "task"}, "owner_corpus": rows})
        _initialize_owner_directives(seed, [{"role": "user", "content": "Read the calendar"}])
        check(seed)


def test_a_legacy_form_carries_by_identity_without_becoming_a_citation(tmp_path, decide):
    import queue
    from pathlib import Path
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_words import carried_owner_corpus, cited_owner_basis, owner_words_contain
    from ouroboros.tools.registry import ToolContext

    card = _component_card(tmp_path)
    values = {"from": "at moonrise", "to": "sunset"}
    assert decide({"request_id": "elm-start", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": values}).json()["delivery"] == "delivered"
    ctx = ToolContext(repo_dir=Path.cwd(), drive_root=tmp_path, task_metadata={})
    ctx.task_id, ctx.current_chat_id = "task-1", 1
    _drain_incoming_messages([], queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
    card_id = card["card_id"]
    message_id = f"card_input:{card_id}:elm-start"
    corpus = carried_owner_corpus(ctx)
    successor = SimpleNamespace(task_id="elm-reader", drive_root=tmp_path,
                                task_metadata={"objective_author": {"kind": "task"}, "owner_corpus": corpus})
    _initialize_owner_directives(successor, [{"role": "user", "content": "Read the elm dates"}])
    for rows in (corpus, successor._owner_directives):
        [row] = rows
        assert (row["msg_id"], row["source"], row["source_task_id"]) == (message_id, "owner_card_input", "task-1")
        assert "was typed is not recorded" in row["content"] and "wrote no words" not in row["content"]
        assert "basis" not in row and "cited" not in row
        target = row["reply_to"]
        assert target["address"] == f"card {card_id} of task task-1" and target["card_id"] == card_id
        assert target["submitted_values"] == values and target["pressed_label"] == "Submit"
        assert "entered_fields" not in target
    for focus in (ctx, successor):
        for text in ("moonrise", "sunset", "moonrise\nsunset", "Submit"):
            assert not owner_words_contain(focus, text) and cited_owner_basis(focus, text)[0] is None
# --- form authorship (#3769): only the owner's own typed text is their words -------------------

def _tea_card(root):
    return write_card(root, chat_id=1, task_id="task-1", title="Tea", fallback_text="Tea order",
                      kind="components", body={"components": [
                          {"type": "form", "title": "Tea order", "submit": {"id": "tea"}, "fields": [
                              {"name": "brew", "type": "text", "default": "oolong"},
                              {"name": "size", "type": "select", "options": ["small", "large"], "default": "small"},
                              {"name": "note", "type": "textarea"}, {"name": "pickup", "type": "text"},
                          ]},
                          {"type": "action", "label": "Show the tea menu", "submit": {"id": "tea_menu"}},
                      ]})


def _drained(tmp_path):
    import queue
    from types import SimpleNamespace

    from ouroboros.loop_round_limits import _drain_incoming_messages

    ctx = SimpleNamespace(task_id="task-1", drive_root=tmp_path)
    _drain_incoming_messages([], queue.Queue(), tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
    return ctx


def test_an_untouched_form_submission_is_data_not_the_owners_words(tmp_path, decide):
    """An explicit empty field list records no independently entered text. All submitted values stay as data."""
    from ouroboros.owner_words import owner_words_contain

    card = _component_card(tmp_path)
    values = {"from": "tea", "to": "juice"}
    assert decide({"request_id": "untouched", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": values, "entered": []}).json()["delivery"] == "delivered"
    [stored] = load_card(tmp_path, card["card_id"])["submissions"]
    assert stored["values"] == values and stored["entered"] == []  # the whole submission stays recorded as data
    ctx = _drained(tmp_path)
    [row] = ctx._owner_directives
    assert row["source"] == "owner_press" and row["content"] == "Submit"
    assert row["reply_to"]["submitted_values"] == values and row["reply_to"]["entered_fields"] == []
    assert not owner_words_contain(ctx, "tea") and not owner_words_contain(ctx, "juice")


def test_a_press_that_does_not_say_what_was_typed_keeps_its_values_as_data_and_claims_nothing(tmp_path, decide):
    """An older page sends no ``entered``: the values stay recorded and visible as the submission's data, neither
    quoted as the owner's words nor recorded as a press without words."""
    from ouroboros.answer_facts import row_words
    from ouroboros.owner_words import cited_owner_basis, owner_words_contain

    card = _component_card(tmp_path)
    values = {"from": "tea", "to": "no ice please"}
    assert decide({"request_id": "older-page", "revision": 1, "decision_id": f"card:{card['card_id']}:dates",
                   "values": values}).json()["delivery"] == "delivered"
    [stored] = load_card(tmp_path, card["card_id"])["submissions"]
    assert stored["values"] == values and "entered" not in stored
    ctx = _drained(tmp_path)
    [row] = ctx._owner_directives
    assert row["source"] == "owner_card_input" and row["reply_to"]["submitted_values"] == values
    assert "whether any of them was typed is not recorded" in row["content"] and "wrote no words" not in row["content"]
    assert "no ice please" not in row["content"] and "entered_fields" not in row["reply_to"]
    assert not owner_words_contain(ctx, "no ice please") and cited_owner_basis(ctx, "no ice please")[0] is None
    assert cited_owner_basis(ctx, "Submit")[0] is None, "nor can its label be cited as a choice without words"
    mail = {"direction": "in", "kind": "card_input", "card_press": {
        "task_id": "task-1", "card_id": card["card_id"], "request_id": "older-page"}}
    assert "not recorded" in row_words(mail, tmp_path) and "no ice please" not in row_words(mail, tmp_path)


def test_entry_filter_keeps_only_nonblank_text_on_a_validated_tea_form(tmp_path):
    from ouroboros.extension_ui_validation import validate_card_components
    from ouroboros.gateway.card_decision import _checked_entered

    card = _tea_card(tmp_path)
    actions = validate_card_components(card["components"])["actions"]
    schema = actions["tea"]
    for raw, action, expected in (
        (None, schema, "must be a list"), ("note", schema, "must be a list"),
        ([""] * 51, schema, "at most 50"), (["pickup"], schema, "no submitted value"),
        ([], actions["tea_menu"], "form action"),
    ):
        filtered, error = _checked_entered(raw, {}, action)
        assert filtered is None and expected in error
    values = {"size": "large", "note": "with lemon", "pickup": "   "}
    # Only exercise the value filter: none of these candidates is submitted or stored.
    assert _checked_entered(["size", "note", "pickup"], values, schema) == (["note"], "")


def test_tea_receipt_recovery_rejoins_only_a_saved_press(tmp_path, decide, monkeypatch):
    from ouroboros import card_store

    monkeypatch.setattr(card_store, "MAX_SUBMISSIONS", 1)
    card = _tea_card(tmp_path)
    first = {"request_id": "first-tea", "decision_id": f"card:{card['card_id']}:tea"}
    order = {**first, "revision": card["revision"], "values": {"note": "with lemon"}}
    assert decide(order).json()["delivery"] == "delivered"
    recovery = {**first, "recover": True}
    recovered = decide(recovery)
    assert recovered.status_code == 200 and recovered.json()["duplicate"] is True, recovered.text
    assert recovered.json()["delivery"] == "delivered" and len(_mail(tmp_path)) == 1
    [stored] = load_card(tmp_path, card["card_id"])["submissions"]
    assert stored["request_id"] == first["request_id"] and stored["values"] == order["values"]
    for change in ({"values": {}}, {"entered": []}, {"recover": False}):
        refused = decide({**recovery, **change})
        assert refused.status_code == 400 and refused.json()["reason_code"] == "card_recovery_invalid", refused.text
    assert load_card(tmp_path, card["card_id"])["submissions"] == [stored]
    # A second ordinary order prunes the first press under the store's normal bound.
    assert decide({**order, "request_id": "other-tea", "values": {"note": "plain"}}).json()["delivery"] == "delivered"
    before = load_card(tmp_path, card["card_id"])["submissions"]
    assert [item["request_id"] for item in before] == ["other-tea"]
    missing = decide(recovery)
    assert missing.status_code == 404 and missing.json()["reason_code"] == "card_press_not_found", missing.text
    assert load_card(tmp_path, card["card_id"])["submissions"] == before and len(_mail(tmp_path)) == 2


def test_a_retried_or_recovered_press_is_told_the_values_it_actually_sent(tmp_path, decide):
    """#7020: a retry or recovery rejoins the recorded press instead of carrying a new body, so its answer names the
    values that were recorded — never a later draft — letting a surface show the submission that was actually sent."""
    card = _component_card(tmp_path)
    decision_id = f"card:{card['card_id']}:dates"
    values = {"from": "Mon", "to": "Fri"}
    fresh = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id, "values": values})
    assert fresh.status_code == 200 and fresh.json()["duplicate"] is False
    assert "values" not in fresh.json(), "a fresh press needs no echo: the surface already holds the draft it sent"
    # A retry under the same id is told the recorded values, whatever the form now holds.
    retry = decide({"request_id": "r1", "revision": 1, "decision_id": decision_id, "values": {"from": "Sat"}})
    assert retry.status_code == 200 and retry.json()["duplicate"] is True
    assert retry.json()["values"] == values, "the retry is told the recorded submission, not its new draft"
    # An explicit recovery is told the same recorded values.
    recovered = decide({"request_id": "r1", "decision_id": decision_id, "recover": True})
    assert recovered.status_code == 200 and recovered.json()["duplicate"] is True
    assert recovered.json()["values"] == values
    assert len(_mail(tmp_path)) == 1, "the rejoin delivers the one recorded press, not a second submission"
