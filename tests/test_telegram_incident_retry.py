"""A helper's host notice leaves its card for the phone only once its root is known to have ended.

``_root_finished`` (skills/telegram/lib/telegram_state.py) follows the window's rule for a root's state. The journal
(lib/telegram_outbox.py) saves with a waiting event only what that filter positively read (``seen``), for the same
filter when its next reading fails. The host's own producer builds the notice on a disposable data root; the shipped
bridge and journal run it against the loopback Bot API origin of tests/test_telegram_outbox.py. Nothing leaves the
machine; no owner token or setting is read.
"""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import task_results, terminal_projection
from supervisor import events_chat_delivery as delivery
from supervisor.terminal_delivery import delivery_id_for, register_delivery, register_pending_delivery
from tests._store_shared import delete_result, seed_result, unreadable_result
from tests._telegram_bridge import _TOKEN, _bridge, _Origin, _run, _until
from tests._terminal_incident import (
    CHILD_TASK,
    SALVAGE_ENGLISH,
    _replayed_rows,
    _wire,
    _worker_final,
)

ROOT = CHILD_TASK["root_task_id"]
READ = {"finished_root": ROOT}  # what the filter saves with a notice that must wait
ANSWER = {"text": "The answer.", "transport": {}}
# The root's own transition recorded that its card waits for its answer: the delivery registry is asked about it.
_OWING = {"canonical_terminal_projection_origin": "terminal_transition", "task_attempt": 1}
_SYNTHESIS = {"root_phase_checkpoint": {"post_task_synthesis": "running"}}
_WORKSPACE = {"workspace_root": "workspace"}
_ROOTS = {  # the root's stored result, the delivery registry, and whether a notice published now goes
    "missing": (None, None, False),
    "unreadable": ({"status": "completed"}, None, False),
    "running": ({"status": "running"}, None, False),
    "interrupted": ({"status": "interrupted"}, None, False),
    "capture pending": ({"status": "completed", **_WORKSPACE, "artifact_status": "pending"}, None, False),
    "capture finalizing": ({"status": "completed", **_WORKSPACE, "artifact_status": "finalizing"}, None, False),
    "capture ready": ({"status": "completed", **_WORKSPACE, "artifact_status": "ready"}, None, True),
    "synthesis": ({"status": "completed", **_SYNTHESIS}, None, False),
    "publication": ({"status": "failed", **_OWING}, "owed", False),
    "registry unreadable": ({"status": "completed", **_OWING}, "{", False),
    "registry malformed": ({"status": "completed", **_OWING}, '{"pending": []}', False),
    "completed": ({"status": "completed"}, None, True),
    "failed": ({"status": "failed"}, None, True),
    "cancelled": ({"status": "cancelled", **_WORKSPACE, "artifact_status": "pending", **_SYNTHESIS}, None, True),
    "published": ({"status": "completed", **_OWING}, "delivered", True),
    "owes nothing": ({"status": "completed"}, "{", True),  # its own record says so: the registry is not asked
}


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A disposable data root, the notice its host published for a salvaged helper, and ``root(state)``."""
    data = tmp_path / "data"
    data.mkdir()
    host, _frames, published = _wire(data, monkeypatch)
    delivery._handle_send_message(_worker_final(data, CHILD_TASK), host)
    [event] = published
    assert (event["system_type"], event["card_row"], event["root_task_id"]) == ("terminal_incident", "timeline", ROOT)
    host.send_with_budget(1, "On it.", task_id=ROOT)  # the root's own row, where the window names its state
    reads = unreadable_result(monkeypatch, ROOT, root=data)
    registry = data / "state" / "terminal_deliveries.json"

    def root(state):
        result, owed, _goes = _ROOTS[state]
        reads["on"] = False
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.unlink(missing_ok=True)
        if result is None:
            delete_result(data, ROOT)
        else:
            seed_result(data, ROOT, result)
        if owed in ("owed", "delivered"):
            text = "The root's answer."
            answer = {"type": "send_message", "chat_id": 1, "task_id": ROOT, "task_attempt": 1, "text": text,
                      "delivery_id": delivery_id_for(ROOT, text)}
            assert register_pending_delivery(data, answer)
            if owed == "delivered":
                assert register_delivery(data, answer["delivery_id"], emitted=answer)
        elif owed is not None:
            registry.write_text(owed, encoding="utf-8")
        reads["on"] = state == "unreadable"

    return SimpleNamespace(data=data, event=event, root=root)


def _notices(origin, start=0):
    """The chats the salvage notice was posted to, refused attempts included."""
    return [form["chat_id"] for form in origin.sent()[start:] if SALVAGE_ENGLISH in form["text"]]


def test_the_window_shows_a_root_unfinished_or_finalizing_exactly_where_a_notice_stays_on_its_card(install):
    """``_ROOTS`` says what the window says: its history endpoint over the same stored states names a phase for the
    root exactly where a helper's notice published then stays on the card (the next test)."""
    for state in ("running", "interrupted", "capture pending", "capture finalizing", "capture ready", "synthesis",
                  "publication", "completed", "failed", "cancelled", "published"):
        install.root(state)
        rows = [row for row in _replayed_rows(install.data) if row.get("task_id") == ROOT]
        assert rows and any(row.get("task_phase") for row in rows) != _ROOTS[state][2], state


@pytest.mark.parametrize("busy", [False, True], ids=["free-queue", "busy-queue"])
def test_a_helpers_notice_goes_only_once_its_root_is_known_to_have_ended(install, busy):
    """Every state of the root, for the salvage notice as its host publishes it, for an incident without a placement
    and for a review's late row: sent at once, or kept behind an earlier message; else nothing of it is saved."""
    unplaced = {key: value for key, value in install.event.items() if key not in ("card_row", "card_row_id")}
    late_review = {"text": "Reviewers rejected the answer after it was delivered.", "role": "system",
                   "system_type": "acceptance_late_settlement", "card_row": "reviews", "task_id": "kid-1",
                   "delegation_role": "subagent", "root_task_id": ROOT, "chat_id": 1, "transport": {}}

    async def scenario():
        async with _Origin(["429:3"] if busy else []) as origin:
            bridge = _bridge(install.data, origin.base)
            if busy:
                await bridge.publish("chat.outbound", ANSWER)
            for state, (_result, _registry, goes) in _ROOTS.items():
                install.root(state)
                for shape, event in (("salvage", install.event), ("unplaced", unplaced), ("review", late_review)):
                    before = len(bridge.records()) + len(origin.sent())
                    await bridge.publish("chat.outbound", event)
                    assert len(bridge.records()) + len(origin.sent()) - before == goes, (state, shape)
            await bridge.drain()
            assert len(_notices(origin)) == 2 * sum(goes for _result, _registry, goes in _ROOTS.values())
            assert bridge.records() == [] and bridge.files() == []
            await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("reload", [False, True], ids=["same-load", "reload"])
@pytest.mark.parametrize(("waits", "lost"), [
    ("429", "unreadable"), ("busy", "registry unreadable"), ("token", "missing"), ("429", "projection missing"),
])
def test_a_notice_whose_root_had_ended_arrives_though_the_root_cannot_be_read_at_its_retry(
    install, waits, lost, reload, monkeypatch,
):
    """Refused with 429, kept behind an earlier message or waiting for a bot token: what its filter read as published
    is saved with this notice alone, and stands in for the reading that fails at its retry."""
    async def scenario():
        async with _Origin([] if waits == "token" else ["429:3"]) as origin:
            bridge = _bridge(install.data, origin.base, **({"token": ""} if waits == "token" else {}))
            install.root("completed")
            if waits == "busy":
                await bridge.publish("chat.outbound", ANSWER)
            await bridge.publish("chat.outbound", install.event)
            *earlier, record = bridge.records()
            assert [item.get("seen") for item in earlier] == ([None] if waits == "busy" else [])
            saved = json.loads((bridge.state / "outbox" / f"{record['id']}.json").read_text(encoding="utf-8"))
            assert saved["seen"] == READ and bool(saved["parts"]) is (waits == "429")
            if lost == "projection missing":  # the skill and outbox survived a core rollback such as v7.14.7
                monkeypatch.delattr(terminal_projection, "terminal_answer_page_view")
            else:
                install.root(lost)
            if reload:
                await bridge.stop()
                bridge = _bridge(install.data, origin.base)
            elif waits == "token":
                bridge.api.granted["TELEGRAM_BOT_TOKEN"] = _TOKEN
                assert bridge.plugin.binding_for(bridge.api).read_now(bridge.api)
            await bridge.drain()
            assert _notices(origin) == ["42"] * (2 if waits == "429" else 1)  # 429: the refused request, its retry
            assert bridge.records() == [] and bridge.files() == []
            await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("state", ["unreadable", "running", "completed"])
@pytest.mark.parametrize("before_filter", [False, True], ids=["older-record", "failed-before-its-filter"])
def test_a_saved_notice_without_that_reading_is_judged_as_if_published_now(install, before_filter, state):
    """That it was saved, has parts or met a 429 proves nothing of its root. One an older version saved, or one saved
    because its run failed before this filter (damaged settings), goes only if its root is read as ended now."""
    async def scenario():
        async with _Origin(["429:3"]) as origin:
            bridge = _bridge(install.data, origin.base)
            install.root("completed")
            if before_filter:
                await bridge.publish("chat.outbound", ANSWER)
                (bridge.state / "settings.json").write_text("{", encoding="utf-8")
            await bridge.publish("chat.outbound", install.event)
            path = bridge.state / "outbox" / f"{bridge.records()[-1]['id']}.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert (saved.pop("seen", None), bool(saved["parts"])) == ((None, False) if before_filter else (READ, True))
            path.write_text(json.dumps(saved), encoding="utf-8")
            await bridge.stop()
            sent = len(origin.sent())
            install.root(state)
            bridge = _bridge(install.data, origin.base)  # its settings are whole again
            await bridge.drain()
            assert _notices(origin, sent) == (["42"] if state == "completed" else [])
            await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("without_projection", [False, True], ids=["current-core", "older-core"])
def test_a_root_open_again_keeps_the_notice_and_holds_nothing_behind_it(install, monkeypatch, without_projection):
    """The saved reading stands in only for one that fails. A root read as open again keeps the notice on its card at
    the retry already due, and the answer and the question behind it go at that same moment."""
    question = {"task_id": "work-9", "question": "Keep the old cache?", "options": [{"label": "Yes"}, {"label": "No"}],
                "chat_id": 1, "transport": {}}

    async def scenario():
        async with _Origin() as origin:
            bridge = _bridge(install.data, origin.base)
            states = ["running", "interrupted", "capture pending", "capture finalizing", "synthesis"]
            if not without_projection:
                states.append("publication")  # only a core with the view can confirm this debt
            for state in states:
                install.root("completed")
                origin.script.append("429:7")
                await bridge.publish("chat.outbound", install.event)
                await bridge.publish("chat.outbound", ANSWER)
                await bridge.publish("chat.quiz", {**question, "quiz_id": state})
                notice, *behind = bridge.waiting()
                assert notice["seen"] == READ and len(behind) == 2, state
                sent, due = len(origin.sent()), bridge.now + 7
                install.root(state)
                with monkeypatch.context() as rolled_back:
                    if without_projection:
                        rolled_back.delattr(terminal_projection, "terminal_answer_page_view")
                    await bridge.drain()
                answered, asked = [form["text"] for form in origin.sent()[sent:]]
                assert ANSWER["text"] in answered and question["question"] in asked, state
                assert (notice["state"], bridge.now) == ("superseded", due), state
            await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("busy", [False, True], ids=["429", "busy-queue"])
def test_that_reading_exempts_a_notice_from_no_other_filter(install, busy):
    """Its retry obeys the chat, the mirror mode and the toggle in force then. One that has asked Telegram for nothing
    yet goes to the chat paired now; one already asked of the earlier chat stops instead."""
    shown = {"TELEGRAM_MIRROR_PROGRESS": "on"}
    changes = {"Telegram-only": {"TELEGRAM_MIRROR_MODE": "telegram_only"}, "no chat": {"TELEGRAM_CHAT_ID": ""},
               "another chat": {"TELEGRAM_CHAT_ID": "77"}, "progress off": {"TELEGRAM_MIRROR_PROGRESS": "off"}}

    async def scenario():
        async with _Origin() as origin:
            bridge = _bridge(install.data, origin.base)
            for name, change in changes.items():
                bridge.settings = shown
                bridge.serve(origin.base)
                install.root("completed")
                origin.script.append("429:3")
                if busy:
                    await bridge.publish("chat.outbound", ANSWER)
                await bridge.publish("chat.outbound", {**install.event, "is_progress": name == "progress off"})
                assert bridge.waiting()[-1]["seen"] == READ, name
                sent = len(origin.sent())
                bridge.settings = {**shown, **change}
                bridge.serve(origin.base)
                install.root("unreadable")
                await bridge.drain()
                assert _notices(origin, sent) == (["77"] if busy and name == "another chat" else []), name
            await bridge.stop()
    _run(scenario)


def test_a_slow_root_read_runs_off_the_extension_loop(install, monkeypatch):
    """The raw test subscriber can enqueue a following message while the read waits off-loop.

    It bypasses PluginAPI's lease, so the queue observation below applies only to this harness.
    """
    entered, release, waited = threading.Event(), threading.Event(), []
    load = task_results.load_task_result

    def slow(root, task_id, *args, **kwargs):
        if str(task_id) == ROOT:
            entered.set()
            waited.append(release.wait(5))  # on the loop nothing could release it: False, never a hang
        return load(root, task_id, *args, **kwargs)

    async def scenario():
        install.root("completed")
        monkeypatch.setattr(task_results, "load_task_result", slow)
        async with _Origin() as origin:
            bridge = _bridge(install.data, origin.base)
            publishing = asyncio.ensure_future(bridge.publish("chat.outbound", install.event))
            await _until(entered.is_set)
            await bridge.publish("chat.outbound", ANSWER)
            behind = [record["state"] for record in bridge.records()]
            release.set()
            await publishing
            await bridge.drain()
            assert (behind, waited) == (["pending"], [True])
            first, second = [form["text"] for form in origin.sent()]
            assert SALVAGE_ENGLISH in first and ANSWER["text"] in second
            await bridge.stop()
    _run(scenario)
