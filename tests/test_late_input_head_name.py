"""#2107: a head that a late answer, or a press on a finished author's card, starts is named by
what it answers: the accepted question, or the card's title as the press recorded it.

The real decision ingress, bridge intake and conversation-lane door (the admission's RUNNING row and the
queue document it publishes), a lane carrier's real body (``worker_process.run_worker_task``: the first
step, the namer at first work, agent.py's own RUNNING record), the supervisor's ``task_named`` handler,
routing receipts and their replay, the works projection, the real park and Resume, and the real Restart
run; only the model body is inert and Light is a double that records what it was asked to name. The
model still reads the host frame and the owner's row keeps the owner's words. The admission name is the
namer's fallback: in Main the one namer at first work reads what the head answers and the owner's words
(never the frame) and may replace it, and the queue row follows; a failed Light call leaves it standing.
Inputs that join the head never rename it, an authored title wins, a missing snapshot falls back to the
owner's own words, and a refused admission leaves no row.
"""
from __future__ import annotations

import logging
import queue as queue_mod
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import pytest

from ouroboros import delegate_restart_records as records
from ouroboros.owner_quiz import reconcile_terminal, record_asked
from ouroboros.task_results import list_task_results, load_task_result
from supervisor import restart_retention, workers
from supervisor.active_activity import get_direct_activity_registry
from tests._main_loop import main_loop as main_loop
from tests._published_tool import published_tool as published_tool
from tests._restart_saved_work_helpers import _ack, _stop_and_boot, enqueue, runtime as runtime
from tests._worker_recovery_helpers import _pool_events
from tests.conversation_carrier_support import dispatched_tasks, install_lane_spare

QUESTION = "Which **database** should the new service use?\nIt writes a lot and reads little."
NAME = "Which database should the new service use?"
QUESTIONS = (("q1", QUESTION), ("q2", "Should migrations run on deploy?"), ("q3", "Keep the old schema?"))
COINED = "Postgres for the new service"


_LIGHTS: list = []  # this test's Light doubles, for _namers_settle_before_the_patches_undo


class _Light:
    """Light as the namer meets it: the client the real ``project_naming.llm_project_name`` is handed
    (``llm_client``). Records each request it is asked to name, then coins ``coin`` or fails. ``hold`` keeps
    the call open until it is set (a namer that settles late)."""

    def __init__(self, coin="", hold=None):
        self.coin, self.hold, self.requests = coin, hold, []
        _LIGHTS.append(self)

    def chat(self, messages, **_kwargs):
        self.requests.append(str(messages[0]["content"]).split("Owner request:\n", 1)[1])
        if self.hold is not None:
            assert self.hold.wait(10)
        if not self.coin:
            raise RuntimeError("Light is unavailable")
        return {"role": "assistant", "content": self.coin}, {}


class _Supervisor:
    """The supervisor's consumer of a carrier's frames, as far as names go: every frame is kept, and a
    ``task_named`` frame reaches the server's own handler (``events.EVENT_HANDLERS``) over the live pool
    table and the bridge. While ``holding``, a ``task_named`` frame is still in flight and kept back; ``release``
    hands the kept ones on, ``crossed`` the last sent first (two carrier processes' frames cross on the way to
    the server); a frame never released was lost with its carrier."""

    def __init__(self, bridge):
        self.bridge, self.frames, self.held, self.holding = bridge, [], [], False

    def put(self, item, *_args, **_kwargs):
        self.frames.append(item)
        if isinstance(item, dict) and item.get("type") == "task_named":
            (self.held.append if self.holding else self._handle)(item)

    def release(self, *, crossed=False):
        held, self.held, self.holding = self.held, [], False
        for item in reversed(held) if crossed else held:
            self._handle(item)

    def _handle(self, item):
        from supervisor.events import EVENT_HANDLERS

        EVENT_HANDLERS["task_named"](item, SimpleNamespace(RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                                                           bridge=self.bridge))


class _Head:
    """The actor a lane carrier runs, with no model: agent.py's own RUNNING record, then the first work
    frame that starts the carrier's namer. ``during`` runs once the head is live, before that record; the
    namer's result settles (its frame handled as the supervisor handles it) while the head still runs;
    ``after`` runs then, as later owner input would. ``returns`` builds the frames its body returns."""

    def __init__(self, root, during=None, after=None, returns=None, settle=True):
        self.env = SimpleNamespace(drive_root=root, budget_drive_root=root)
        self._task_started_ts = time.time()
        self.root, self.during, self.after, self.returns, self.settle = root, during, after, returns, settle
        self.task, self.live, self.named = None, [], []

    def handle_task(self, task):
        from ouroboros.agent import OuroborosAgent

        self.task = task
        if self.during is not None:
            self.during(task)
        OuroborosAgent._persist_running_record(self, task)
        self.live = _names(self.root, task["id"])  # at its start, before its first work
        # The first non-addressing tool call: the frame that starts a Main turn's namer.
        self._event_queue.put({"type": "log_event", "data": {
            "task_id": task["id"], "type": "tool_call_started", "tool": "repo_read"}})
        if self.settle:
            _join_namers(task["id"])
        self.named = _names(self.root, task["id"])
        if self.after is not None:
            self.after(task)
        return self.returns(task) if self.returns is not None else []


def _names(root, task_id):
    """The head's name as its queue consumers read it: its queue row (what a park, a detach or a Resume
    takes), the published queue document (what a Restart restores) and the owner's works list."""
    from ouroboros.queue_observation import load_queue_document
    from tests._work_projection_shared import state_fields

    live = (workers.RUNNING.get(task_id) or {}).get("task") or next(
        (row for row in workers.PENDING if row.get("id") == task_id), {})
    document = load_queue_document(root)
    rows = [*(document.get("running") or []), *(document.get("pending") or [])]
    published = next((row.get("task") or {} for row in rows
                      if str((row.get("task") or {}).get("id") or "") == task_id), {})
    works = [work.get("name") for work in state_fields(root)["works"] if task_id in work["members"]["ids"]]
    return [live.get("suggested_name"), published.get("suggested_name"), works]


def _lane(root, monkeypatch, coin="", *, hold=None, carrier=True):
    """The real decision ingress and bridge over ``root``, Light ``_Light(coin, hold)``; with ``carrier``, an
    initialized queue (its document is published) and one READY lane spare."""
    import supervisor.message_bus as mb
    from tests.test_quiz_answer import _decision_app
    from tests.test_quiz_late_answer import _late_bridge

    spare = None
    if carrier:
        from supervisor import conversation_lane
        from tests._budget_pause_exact_helpers import _install_queue
        from tests.conversation_carrier_support import install_lane_spare

        _install_queue(root, monkeypatch)
        monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)  # the one spare carries the head
        monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
        monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
        spare = install_lane_spare(workers)
        assert workers.open_repo_writer_admission()
    bridge, frames = _late_bridge(root, monkeypatch)
    monkeypatch.setattr(mb, "load_state", lambda: {"session_id": "s-1"})
    monkeypatch.setattr(mb, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(workers, "get_event_q", lambda: queue_mod.Queue())
    # Light reaches the namer as its client, never as ``ouroboros.llm.LLMClient``: a module the lane imports first
    # (the carrier's ``agent`` and its loop) would keep that name bound to Light for the rest of the process (#2853).
    from ouroboros import project_naming

    light, namer = _Light(coin, hold), project_naming.llm_project_name
    monkeypatch.setattr(project_naming, "llm_project_name",
                        lambda *args, **kwargs: namer(*args, **{**kwargs, "llm_client": light}))
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "light-test")
    for send in ("chat", "chat_async"):  # any other model client of the lane sends nothing
        monkeypatch.setattr(f"ouroboros.llm.LLMClient.{send}", lambda *_a, **_k: pytest.fail("no provider call"))
    get_direct_activity_registry().clear()
    return SimpleNamespace(bridge=bridge, frames=frames, app=_decision_app(root, monkeypatch), light=light,
                           spare=spare, supervisor=_Supervisor(bridge))


def _admit(lane, args, kwargs, head):
    """The owner's message through the real door to the lane spare; its RUNNING row's name; then the
    carrier's real body with ``head`` (``conversation_carrier_support.carry``)."""
    from supervisor.worker_chat_lane import handle_chat_direct
    from tests.conversation_carrier_support import carry

    before = set(workers.RUNNING)
    handle_chat_direct(*args, **kwargs)
    [task_id] = [tid for tid, meta in workers.RUNNING.items()
                 if meta.get("lane") == "conversation" and tid not in before]
    admitted = workers.RUNNING[task_id]["task"].get("suggested_name")
    [ran] = carry(workers, lane.spare, head, out_q=lane.supervisor)
    assert ran["id"] == task_id
    return admitted


def _intake(root, monkeypatch, bridge, running=None):
    """One pass of the real bridge intake, its threads inline; returns the fresh heads it started."""
    import server
    from tests.test_v6730_origin_invariant import _ImmediateThread

    started: list = []
    ctx = SimpleNamespace(
        DRIVE_ROOT=root, PENDING=[], RUNNING=dict(running or {}),
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1, "session_id": "s-1"},
        update_state=lambda fn: fn({"owner_id": 1, "owner_chat_id": 1}),
        consciousness=SimpleNamespace(inject_observation=lambda _t: None, pause=lambda: None, resume=lambda: None),
        get_chat_agent=lambda: SimpleNamespace(_busy=False),
        handle_chat_direct=lambda *a, **k: started.append((a, k)),
        send_with_budget=lambda *a, **k: None,
    )
    with monkeypatch.context() as inline:
        inline.setattr(threading, "Thread", _ImmediateThread)
        server._process_bridge_updates(bridge, 0, ctx)
    return started


def _room(root, room):
    """Main, or the Project room ``racer``: its chat id and how a receipt labels a work there."""
    if room == "main":
        return 1, lambda name: name
    from ouroboros.project_facts import project_display_name
    from ouroboros.projects_registry import create_project

    project = create_project(root, "racer")
    shown = project_display_name(project.get("name"), project["id"])
    return int(project["chat_id"]), lambda name: f"{shown} › {name}"


def _asker(root, chat_id):
    """task-1 asked its questions in ``chat_id`` and finished."""
    for quiz_id, question in QUESTIONS:
        record_asked(root, "task-1", quiz_id=quiz_id, question=question, options=["sqlite", "postgres"],
                     assumption="sqlite meanwhile", chat_id=chat_id)
    reconcile_terminal(root, "task-1")


def _answer(lane, quiz_id, option_index, request_id):
    from tests.test_quiz_answer import _post

    response = _post(lane.app, {"request_id": request_id, "decision_id": f"quiz:task-1:{quiz_id}",
                                "option_index": option_index})
    assert response.status_code == 200 and response.json()["forwarded"] is True, response.text


def _join_namers(task_id):
    for thread in threading.enumerate():
        if thread.name in {f"namer-{task_id}", f"namer-call-{task_id}"}:
            thread.join(10)
            assert not thread.is_alive()


@pytest.fixture(autouse=True)
def _namers_settle_before_the_patches_undo(monkeypatch):
    """A namer a test leaves waiting in Light (a ``hold`` never set: the test failed or ended first) is released and
    joined while this test's patches still stand, never finishing later in the next test's queue and Light. Its
    ``monkeypatch`` argument orders this teardown before monkeypatch's own undo."""
    previous_threads = set(threading.enumerate())
    yield
    lights, _LIGHTS[:] = list(_LIGHTS), []
    for light in lights:
        if light.hold is not None:
            light.hold.set()
    for thread in threading.enumerate():
        if thread not in previous_threads and thread.name.startswith("namer-"):
            thread.join(10)
            assert not thread.is_alive(), f"{thread.name} did not settle"


def _receipt(lane, root, client_message_id, chat_id):
    """The joined input's receipt as the live frame says it, and whether a reload replays the same."""
    from tests.test_routing_receipt_facts import _annotation_frames, _replay, _shown

    frames = [frame for frame in _annotation_frames(lane.frames) if frame.get("client_message_id") == client_message_id]
    frame = frames[0] if len(frames) == 1 else {}
    return [frame.get("action"), frame.get("status"), frame.get("target_label"), frame.get("target_titles"),
            bool(frame) and _shown(_replay(root, client_message_id, chat_id)) == _shown(frame)]


def _observe(root, lane, head, admitted, joined, chat_id):
    """What every consumer shows for the head once it ended: its admitted name, its queue row, published
    document and works name at its start and after the namer, Light's requests, its RUNNING row, the live
    name frames, the receipts of the inputs that joined it before and after the namer (live and replayed),
    and those inputs waiting in its mailbox."""
    from ouroboros.owner_mailbox import drain_owner_entries

    tid = head.task["id"]
    return {
        "admitted": admitted, "at_start": head.live, "after_namer": head.named,
        "light_requests": list(lane.light.requests),
        "running_row": (load_task_result(root, tid) or {}).get("suggested_name"),
        "task_named": [frame["suggested_name"] for frame in lane.frames
                       if frame.get("type") == "task_named" and frame.get("task_id") == tid],
        "receipts": [_receipt(lane, root, client_message_id, chat_id) for client_message_id in joined],
        "joined_unread": len(drain_owner_entries(root, tid, set())),
    }


def _expected(seed, label, *, light_request="", coined=""):
    """The head named ``seed`` at admission; in Main Light was asked ``light_request`` and coined ``coined``."""
    final = coined or seed
    return {"admitted": seed, "at_start": [seed, seed, [seed]], "after_namer": [final, final, [final]],
            "light_requests": [light_request] if light_request else [], "running_row": final,
            "task_named": [seed, coined] if coined else [seed],
            "receipts": [["mailbox_delivery", "delivered", label(seed), [seed], True],
                         ["mailbox_delivery", "delivered", label(final), [final], True]],
            "joined_unread": 2}


@pytest.mark.parametrize("room,coin", [("main", COINED), ("main", ""), ("project", "")],
                         ids=["main-light-coins", "main-light-fails", "project"])
def test_a_late_answer_head_is_named_by_its_question_on_every_surface(tmp_path, monkeypatch, room, coin):
    from ouroboros.owner_quiz import late_answer_model_text
    from tests.test_quiz_late_answer import LATE_HEAD, _accepted_rows

    chat_id, label = _room(tmp_path, room)
    _asker(tmp_path, chat_id)
    lane = _lane(tmp_path, monkeypatch, coin)
    _answer(lane, "q1", 1, "r1")
    [(args, kwargs)] = _intake(tmp_path, monkeypatch, lane.bridge)

    def joined(quiz_id, request_id):  # the asker's next late answer arrives while the head runs
        def answer(_task):
            _answer(lane, quiz_id, 0, request_id)
            assert _intake(tmp_path, monkeypatch, lane.bridge, workers.RUNNING) == [], "it joins its live head"
        return answer

    head = _Head(tmp_path, during=joined("q2", "r2"), after=joined("q3", "r3"))
    admitted = _admit(lane, args, kwargs, head)

    # The model's frame and the owner's words are untouched.
    assert head.task["text"] == late_answer_model_text(tmp_path, kwargs["task_metadata"]["late_answer"], args[1])
    assert head.task["text"].startswith(LATE_HEAD.format("task-1") + "\n[Owner quiz answer] quiz q1")
    assert args[1] == "2. postgres" == _accepted_rows(tmp_path, "quiz_late_answer:task-1:q1")[0]["text"]
    assert head.task["origin_message_text"] == "2. postgres"
    light = " ".join(f"{QUESTION}\n2. postgres".split()) if room == "main" else ""
    assert _observe(tmp_path, lane, head, admitted, ["quiz_late_answer:task-1:q2", "quiz_late_answer:task-1:q3"],
                    chat_id) == _expected(NAME, label, light_request=light, coined=coin)


@pytest.mark.parametrize("room,coin", [("main", COINED), ("main", ""), ("project", "")],
                         ids=["main-light-coins", "main-light-fails", "project"])
def test_a_card_press_head_is_named_by_the_cards_title_on_every_surface(tmp_path, monkeypatch, room, coin):
    from ouroboros.gateway.card_decision import card_press_model_text
    from tests.test_card_press_thread import _card, _press
    from tests.test_quiz_late_answer import _accepted_rows

    chat_id, label = _room(tmp_path, room)
    lane = _lane(tmp_path, monkeypatch, coin)
    card = _card(tmp_path, chat_id, bridge=lane.bridge)
    assert _press(lane.app, card, "r1")["delivery"] == "forwarded"
    [(args, kwargs)] = _intake(tmp_path, monkeypatch, lane.bridge)

    def joined(request_id):
        def press(_task):
            assert _press(lane.app, card, request_id)["delivery"] == "forwarded"
            assert _intake(tmp_path, monkeypatch, lane.bridge, workers.RUNNING) == [], "it joins its live head"
        return press

    head = _Head(tmp_path, during=joined("r2"), after=joined("r3"))
    admitted = _admit(lane, args, kwargs, head)

    assert head.task["text"] == card_press_model_text(tmp_path, kwargs["task_metadata"]["card_press"], "Book it")
    assert head.task["text"].startswith("[Card input] The owner pressed «Book it» on the card «Flights»")
    assert args[1] == "Book it" == _accepted_rows(tmp_path, f"card_input:{card['card_id']}:r1")[0]["text"]
    joined_ids = [f"card_input:{card['card_id']}:{request_id}" for request_id in ("r2", "r3")]
    assert _observe(tmp_path, lane, head, admitted, joined_ids, chat_id) == _expected(
        "Flights", label, light_request="Flights Book it" if room == "main" else "", coined=coin)


def _snapshot_answer(root):
    """task-1's q1 answered after it finished, with the host's accepted snapshot the ingress carries."""
    from tests.test_quiz_late_answer import _answered_late

    block = _answered_late(root, option_index=1)
    return {"task_id": "task-1", "quiz_id": "q1", "answer_snapshot": {"task_id": "task-1", "quiz": block}}


def _turn(lane, root, words, metadata, head=None):
    """One owner message with ``metadata`` admitted and carried: the head that ran it."""
    head = head or _Head(root)
    _admit(lane, (1, words, None), {"task_metadata": metadata}, head)
    return head


def test_an_ordinary_turn_keeps_its_namer_and_a_typed_one_without_provenance_is_ordinary(tmp_path, monkeypatch):
    """The control: an owner turn without valid late-input provenance gets no admission name and is not born
    named, and the first work still asks Light to name its own text; a failure falls back to that text. Its
    queue row stays nameless after the namer's frame: such a row keeps reading its durable result."""
    lane = _lane(tmp_path, monkeypatch)
    heads = [_turn(lane, tmp_path, words, metadata)
             for words, metadata in (("what else is open?", {"client_message_id": "m-1"}),
                                     ("2. postgres", {"client_message_id": "m-2",
                                                      "late_answer": {"task_id": "task-1"}}))]
    for head, words in zip(heads, ("what else is open?", "2. postgres")):
        assert (head.task["text"], head.task.get("suggested_name"), head.live[0], head.named[0]) == (
            words, None, None, None)
        assert load_task_result(tmp_path, head.task["id"])["suggested_name"] == words
    assert lane.light.requests == ["what else is open?", "2. postgres"]
    assert [frame["suggested_name"] for frame in lane.frames if frame.get("type") == "task_named"] == [
        "what else is open?", "2. postgres"], "only the namer's own fallback, as before"


@pytest.mark.parametrize("kind", ["late_answer", "card_press"])
def test_a_head_without_its_snapshot_is_named_by_the_owners_own_words(tmp_path, monkeypatch, kind):
    """A message accepted without the question snapshot (an older intake), or a press whose stored press can no
    longer be read, keeps its frame's disclosure; the owner's words name it and are all Light is asked to name,
    never a question re-read or invented for it, nor the frame."""
    from tests.test_card_press_thread import _card

    lane = _lane(tmp_path, monkeypatch)
    if kind == "late_answer":
        _snapshot_answer(tmp_path)  # the canonical block exists; the message just does not carry it
        words, metadata = "prod parity", {"late_answer": {"task_id": "task-1", "quiz_id": "q1"}}
    else:
        card = _card(tmp_path, 1)
        words, metadata = "Book it", {"card_press": {"task_id": "task-1", "card_id": card["card_id"],
                                                     "request_id": "gone"}}
    head = _turn(lane, tmp_path, words, {"client_message_id": "late-1", **metadata})
    assert head.task["text"] != words, "the model still reads its host frame"
    assert (head.task.get("suggested_name"), load_task_result(tmp_path, head.task["id"]).get("suggested_name"),
            lane.light.requests) == (words, words, [words])


def test_an_authored_title_wins_and_needs_no_namer(tmp_path, monkeypatch):
    lane = _lane(tmp_path, monkeypatch, COINED)
    head = _turn(lane, tmp_path, "2. postgres", {
        "client_message_id": "quiz_late_answer:task-1:q1", "late_answer": _snapshot_answer(tmp_path),
        "title": "Release plan"})
    assert (head.task.get("suggested_name"), head.live, head.named,
            load_task_result(tmp_path, head.task["id"]).get("suggested_name"), lane.light.requests) == (
        "Release plan", ["Release plan", "Release plan", ["Release plan"]],
        ["Release plan", "Release plan", ["Release plan"]], "Release plan", [])


@pytest.mark.parametrize("change", ["retitled", "removed"])
def test_a_press_admitted_after_its_card_changed_reads_the_press_it_accepted(tmp_path, monkeypatch, change):
    """The frame and the name both come from the stored press, which keeps the title it was made on: a card
    another author retitled since names the head by the title the owner pressed; a card whose file is gone is
    disclosed in the frame and the owner's words name the head."""
    from ouroboros.card_store import _card_path, record_submission, write_card
    from tests.test_card_press_thread import ACTION, _card

    lane = _lane(tmp_path, monkeypatch)
    card = _card(tmp_path, 1)
    record_submission(tmp_path, card["card_id"], request_id="r1", action_id="book", label="Book it", values=None,
                      once=False, revision=1)
    if change == "retitled":
        write_card(tmp_path, chat_id=1, task_id="task-2", title="Trains", fallback_text="C or D", kind="components",
                   body={"components": [ACTION], "data": {}}, replace=card["card_id"])
    else:
        _card_path(tmp_path, card["card_id"]).unlink()
    press = {"task_id": "task-1", "card_id": card["card_id"], "request_id": "r1"}
    head = _turn(lane, tmp_path, "Book it", {"client_message_id": f"card_input:{card['card_id']}:r1",
                                             "card_press": press})
    if change == "retitled":
        assert head.task["text"] == (f"[Card input] The owner pressed «Book it» on the card «Flights» that task "
                                     f"task-1 showed (card {card['card_id']}). The label is the text of task task-1; "
                                     "no words of their own.")
        assert (head.task["suggested_name"], lane.light.requests) == ("Flights", ["Flights Book it"])
    else:
        assert head.task["text"] == ("[Card input] The accepted submission on task task-1's card is unavailable. "
                                     "The stored display text does not establish the owner's wording:\nBook it")
        assert (head.task["suggested_name"], lane.light.requests) == ("Book it", ["Book it"])


@pytest.mark.parametrize("settles", ["before_the_park", "after_the_resume",
                                     "lost_in_a_restart"])
def test_a_parked_head_keeps_the_coined_name_into_its_resumed_attempt(tmp_path, monkeypatch, settles):
    """A Main head whose namer coined a name is paused and parked by the supervisor (RUNNING -> PENDING, the
    one path a park and a detach take), then Resumed on its conversation carrier (never the idle project worker beside
    it), whose resumed attempt runs no namer. The namer writes
    the record before its ``task_named`` frame, and the server handles that frame before the park, after it,
    after the Resume handed the worker the row's older copy, crossed with the resumed attempt's own first frame
    (two carrier processes' frames), or never: it was lost with its carrier when the application restarted
    (the real stop, snapshot and restore). Each time the resumed head's queue row, published document, works
    list, start record, live card and the receipt of the next answer joining it end on the coined name."""
    from ouroboros import budget_pause
    from supervisor import queue
    from supervisor.worker_process import run_worker_task
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _quiet_external
    from tests.conversation_carrier_support import dispatched_tasks, install_lane_spare, park_lane_pause
    from tests.worker_pool_support import affirm_ready

    _asker(tmp_path, 1)
    hold = threading.Event()
    lost, crossing = settles == "lost_in_a_restart", settles == "crossing_the_resumed_start"
    late = settles in {"after_the_park", "after_the_resume", "crossing_the_resumed_start"}  # Light answers late
    early = settles in {"before_the_park", "after_the_park", "lost_in_a_restart"}  # coined before the Resume
    lane = _lane(tmp_path, monkeypatch, COINED, hold=hold if late else None)
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    _answer(lane, "q1", 1, "r1")
    [(args, kwargs)] = _intake(tmp_path, monkeypatch, lane.bridge)

    def pause(task):  # the turn's exact pause, as its loop requests it and its body returns it
        ctx, limit = _loop_ctx(tmp_path, task["id"], direct=True)
        ctx.current_chat_id = 1
        with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
            budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global",
                                       reason_text="budget")
        return [budget_pause.pause_event(task, raised.value.pause)]

    def settle(_task=None):  # the first attempt's namer settles: its record, then its frame
        hold.set()
        _join_namers(head.task["id"])

    in_flight = (lambda _task: setattr(lane.supervisor, "holding", True)) if lost else None  # its namer's frame
    head = _Head(tmp_path, during=in_flight, returns=pause, settle=not late)
    _admit(lane, args, kwargs, head)
    tid = head.task["id"]
    [event] = [frame for frame in lane.supervisor.frames if frame.get("type") == "budget_pause"]
    park_lane_pause(event, worker_id=lane.spare.wid)
    budget_pause.end_dispatch_fence(tid)
    assert tid not in workers.RUNNING and [row["id"] for row in workers.PENDING] == [tid]
    if settles == "after_the_park":
        settle()
    if lost:  # the frame dies with its carrier: the application stops and the next generation restores the queue
        lane.supervisor.held, lane.supervisor.holding = [], False
        monkeypatch.setattr(workers, "WORKERS", {})
        _pool_events(workers, monkeypatch)
        _stop_and_boot(queue, workers)
    parked = _names(tmp_path, tid)

    assert queue.resume_budget_paused_task(tid)["ok"]
    if lost:  # the restart's pool: its lane spare again
        lane.spare = install_lane_spare(workers)
    sent: list = []  # one READY idle project worker beside the lane's spare
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, in_q=SimpleNamespace(put=sent.append)))
    workers.assign_tasks()
    [resumed] = dispatched_tasks(lane.spare)
    assert not [row for row in sent if row.get("type") != "worker_quiescence"], "my human's head returns on its lane"
    if settles == "after_the_resume":
        settle()
    lane.supervisor.holding = crossing
    again = _Head(tmp_path, during=settle if crossing else None)
    run_worker_task(again, dict(resumed), wid=lane.spare.wid, out_q=lane.supervisor, repo_dir=str(tmp_path),
                    drive_root=str(tmp_path))
    if crossing:  # the first attempt's frame reaches the server first, the resumed attempt's own first frame last
        lane.supervisor.release(crossed=True)
    _answer(lane, "q2", 0, "r2")
    assert _intake(tmp_path, monkeypatch, lane.bridge, running=workers.RUNNING) == []

    coined, admitted = [COINED, COINED, [COINED]], [NAME, NAME, [NAME]]
    assert {
        "first_attempt": head.named[0], "parked": parked, "dispatched": resumed["suggested_name"],
        "resumed_start": again.live, "after": _names(tmp_path, tid),
        "record": load_task_result(tmp_path, tid).get("suggested_name"),
        "live_card": [frame["suggested_name"] for frame in lane.frames
                      if frame.get("type") == "task_named" and frame.get("task_id") == tid][-1],
        "receipt": _receipt(lane, tmp_path, "quiz_late_answer:task-1:q2", 1),
    } == {
        "first_attempt": COINED if settles == "before_the_park" else NAME, "parked": coined if early else admitted,
        "dispatched": COINED if early else NAME, "resumed_start": admitted if crossing else coined, "after": coined,
        "record": COINED, "live_card": COINED, "receipt": ["mailbox_delivery", "delivered", COINED, [COINED], True],
    }
    assert lane.light.requests[0] == " ".join(f"{QUESTION}\n2. postgres".split())


@pytest.mark.parametrize("failure", ["busy", "unreadable"])
def test_a_result_the_handler_cannot_read_leaves_the_rows_name_standing(tmp_path, monkeypatch, caplog, failure):
    """The server's ``task_named`` handler reads a named row's result off Q and never waits on a busy store. When
    that read fails (the zero-wait probe meets contention, or the record cannot be read) the row's own name stands
    and is what the bridge broadcasts, logged: an older birth frame never renames a head whose row already carries
    its coined name. A newer name the namer wrote meanwhile waits for the next frame that reads it."""
    import ouroboros.task_results as task_results
    from ouroboros.store import StoreBusy, bounded_wait
    from ouroboros.task_results import write_task_result
    from supervisor.queue import _queue_lock

    _asker(tmp_path, 1)
    lane = _lane(tmp_path, monkeypatch, COINED)
    _answer(lane, "q1", 1, "r1")
    [(args, kwargs)] = _intake(tmp_path, monkeypatch, lane.bridge)
    head = _Head(tmp_path)
    _admit(lane, args, kwargs, head)
    tid, read, reads = head.task["id"], task_results.load_task_result, []

    def unread(root, task_id, **options):
        if task_id != tid:
            return read(root, task_id, **options)
        reads.append((_queue_lock._is_owned(), bounded_wait(10.0)))  # under Q? how long may it wait?
        if failure == "busy":
            raise StoreBusy("database is locked", reason="contention")
        raise ValueError(f"task result authority is unreadable or invalid: task:{task_id}")

    def frame(name, *, readable):
        with monkeypatch.context() as patched, caplog.at_level(logging.WARNING, logger="supervisor.conversation_lane"):
            if not readable:
                patched.setattr(task_results, "load_task_result", unread)
            lane.supervisor.put({"type": "task_named", "task_id": tid, "suggested_name": name})
        shown = [item["suggested_name"] for item in lane.frames if item.get("type") == "task_named"
                 and item.get("task_id") == tid]
        return [_names(tmp_path, tid), shown[-1]]

    coined, final = [COINED, COINED, [COINED]], "Postgres, with a write-ahead log"
    assert frame(NAME, readable=False) == [coined, COINED]  # an older birth frame
    write_task_result(tmp_path, tid, load_task_result(tmp_path, tid)["status"], suggested_name=final)
    # the namer's newer name, its result unread: the row waits; the works list reads a lane turn's record itself
    assert frame(final, readable=False) == [[COINED, COINED, [final]], COINED]
    assert frame(final, readable=True) == [[final, final, [final]], final]
    assert (head.named, reads) == (coined, [(False, 0.0), (False, 0.0)])
    assert [record.levelno for record in caplog.records
            if record.name == "supervisor.conversation_lane" and tid in record.getMessage()] == [logging.WARNING] * 2


@pytest.mark.parametrize("returns_named", [True, False])
def test_a_refused_head_leaves_no_row_and_a_deferred_one_is_saved_with_its_name(runtime, monkeypatch,  # noqa: F811
                                                                                 returns_named):
    """Restart intake closed (a named return) refuses the late answer before any row exists; otherwise
    it is saved for after Restart, its admission receipt carrying the name by value. Neither one runs,
    publishes a name early, or leaves a RUNNING row."""
    from ouroboros import server_restart
    from supervisor.worker_chat_lane import handle_chat_direct

    root = runtime.root
    lane = _lane(root, monkeypatch, carrier=False)
    late = _snapshot_answer(root)
    notices: list = []
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: notices.append(a[1]))
    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("the head must not run"))
    monkeypatch.setattr(server_restart, "agent_restart_pending", lambda: True)
    monkeypatch.setattr(server_restart, "agent_restart_draining", lambda: True)  # only the drain saves a turn
    if returns_named:
        monkeypatch.setitem(runtime.queue.RETURNS_NAMED, "door", "managed_update")
    before = {row["task_id"] for row in list_task_results(root)}
    running = set(runtime.workers.RUNNING)
    handle_chat_direct(1, "2. postgres", None,
                       task_metadata={"client_message_id": "quiz_late_answer:task-1:q1", "late_answer": late})

    assert lane.light.requests == [] and set(runtime.workers.RUNNING) == running
    assert not [frame for frame in lane.frames if frame.get("type") == "task_named"]
    rows = [row for row in list_task_results(root) if row["task_id"] not in before]
    if returns_named:
        assert notices == ["Restart intake is closed. This turn was not accepted; send it after Restart."]
        assert rows == [] and runtime.queue.PENDING == []
        return
    assert notices == ["Saved for execution after Restart."]
    [saved] = runtime.queue.PENDING
    [row] = rows
    assert (saved["suggested_name"], saved["text"]) == ("Which db for the pilot?", "2. postgres")
    assert (row["task_id"], row["status"], row["host_admission"]["status"], row.get("suggested_name")) == (
        saved["id"], "scheduled", "accepted", "Which db for the pilot?")


def test_a_head_saved_for_restart_keeps_its_name_through_the_real_return(runtime, monkeypatch):  # noqa: F811
    """A late answer arriving while an accepted Restart drains is saved for after it; the real Restart writes the queue
    snapshot, the next generation restores it and returns the head to a worker, whose real start records it. Its
    admission name rides every hop: the works list names the running head, its RUNNING record keeps it, and the
    asker's next answer, joining it, is received under that name live and after a reload. A row saved without a
    name stays nameless: none is invented."""
    from ouroboros import agent_task_pipeline as pipeline
    from supervisor.worker_chat_lane import handle_chat_direct
    from supervisor.worker_process import run_worker_task
    from tests._work_projection_shared import state_fields
    from tests._restart_saved_work_helpers import accept, worker

    root = runtime.root
    _asker(root, 1)
    lane = _lane(root, monkeypatch, carrier=False)
    accept(runtime)
    monkeypatch.setattr(runtime.workers, "_get_chat_agent", lambda: pytest.fail("the head must wait for Restart"))
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: None)
    _answer(lane, "q1", 1, "r1")
    [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)
    with monkeypatch.context() as drain:
        drain.setattr("ouroboros.server_restart.agent_restart_draining", lambda: True)  # it arrives in the drain
        handle_chat_direct(*args, **kwargs)
    saved = runtime.queue.PENDING[-1]
    enqueue(runtime, "older-1", chat_id=1)

    # The requester finishes, the accepted Restart runs, and the next generation boots from its snapshot.
    _, _delivered = worker(runtime, monkeypatch)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    final_events: list = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=root, repo_dir=root), None, None, final_events,
        {**runtime.workers.RUNNING["requester"]["task"], "chat_id": 0, "text": "A"}, "Finished A", {"rounds": 1},
        {"tool_calls": [], "reasoning_notes": []}, 0, root / "logs", ctx=runtime.ctx)
    runtime.workers.RUNNING.pop("requester")
    runtime.server._check_pending_restart_drain(runtime.host)
    for name, stand_in in (("_safe_restart_serialized", lambda *a, **k: (True, "")),
                           ("_begin_task_teardown", lambda **k: ("cancelled", "restart")),
                           ("_managed_update_pending_kwargs", lambda: {}), ("_request_restart_exit", lambda: None)):
        monkeypatch.setattr(runtime.server, name, stand_in)
    runtime.host.safe_restart, runtime.host.update_state = (lambda **k: (True, "")), (lambda f: f({}))
    runtime.host.kill_workers = lambda **k: None
    runtime.server._handle_restart_in_supervisor(final_events[-1], runtime.host)
    _ack(root, runtime.server._planned_delegate_restart_transaction_id)
    monkeypatch.setattr(runtime.workers, "WORKERS", {})
    _pool_events(runtime.workers, monkeypatch)
    runtime.restart._AGENT_RESTART.clear()
    runtime.queue.RETURNS_NAMED.clear()
    _stop_and_boot(runtime.queue, runtime.workers)
    restored = {row["id"]: dict(row) for row in runtime.queue.PENDING}
    spare = install_lane_spare(runtime.workers)  # my human's saved words return where a conversation runs, not in a work's slot
    runtime.workers.assign_tasks()
    returned = dispatched_tasks(spare)
    names = {work["work_id"]: work.get("name") for work in state_fields(root)["works"]}
    [handed] = [task for task in returned if task["id"] == saved["id"]]
    head = _Head(root)
    run_worker_task(head, dict(handed), wid=0, out_q=lane.supervisor, repo_dir=str(root), drive_root=str(root))

    _answer(lane, "q2", 0, "r2")
    assert _intake(root, monkeypatch, lane.bridge, running=runtime.workers.RUNNING) == []
    assert ([row["id"] for row in returned], restored[saved["id"]].get("suggested_name"),
            restored["older-1"].get("suggested_name"), names.get(saved["id"]), names.get("older-1"),
            load_task_result(root, saved["id"]).get("suggested_name"),
            [frame["suggested_name"] for frame in lane.frames
             if frame.get("type") == "task_named" and frame.get("task_id") == saved["id"]],
            _receipt(lane, root, "quiz_late_answer:task-1:q2", 1)) == (
        [saved["id"]], NAME, None, NAME, "", NAME, [NAME], ["mailbox_delivery", "delivered", NAME, [NAME], True])


@pytest.mark.parametrize("restart", [False, True], ids=["same-generation", "late-after-return-cut"])
def test_update_refused_quiz_admits_its_exact_seed_once(runtime, monkeypatch, restart, main_loop):  # noqa: F811
    from ouroboros.delegate_recovery import active_restart_transaction
    from supervisor import conversation_lane, restart_retention
    from supervisor.worker_chat_lane import ConversationRefusal, handle_chat_direct

    root = runtime.root
    elsewhere, _ = _room(root, "project")  # a real unrelated chat with a provable registry
    _asker(root, 1)
    lane = _lane(root, monkeypatch, carrier=False)
    _pool_events(workers, monkeypatch)
    lane.bridge.handle_web_message("An older decision, before the answer", client_message_id="earlier")
    _intake(root, monkeypatch, lane.bridge)
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    tx = "admitting-apply"
    from ouroboros.chat_chain import format_address, row_address
    from supervisor import message_bus

    def question(quiz_id):
        row = message_bus.log_chat("out", 1, 0, "Same label", task_id="task-1", record_type="quiz",
                                   client_message_id=f"quiz_publication:task-1:{quiz_id}",
                                   quiz={"quiz_id": quiz_id, "state": "open"})
        return format_address(row_address(row))

    here, other = question("q1"), question("q2")
    from ouroboros import question_answers
    from ouroboros.dialogue_store import accepted_row
    from ouroboros.dialogue_provenance import recorded_author

    deliver = question_answers.deliver_answer

    def delayed(*args, **kwargs):
        # The decision exists, but its named turn has not arrived. Neither provider times nor that later
        # position can serve as a lower bound. Even a later row bearing an earlier date cannot hide this one.
        lane.bridge.handle_web_message("Wait for confirmation.", client_message_id="before-forward")
        message_bus.log_chat("out", 1, 0, "Earlier event", ts="2020-01-01T00:00:00+00:00", drive_root=root)
        return deliver(*args, **kwargs)

    with monkeypatch.context() as gate:
        # runtime's default test binding opens the logical gate; actually close it here.
        gate.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        gate.setattr(workers, "repo_writer_task_allowed", lambda task: False)
        gate.setattr(workers, "_repo_writer_return_id", tx, raising=False)
        if restart:
            restart_retention.prepare_restart_returns(root, {}, [], transaction_id=tx)
        with monkeypatch.context() as delayed_delivery:
            delayed_delivery.setattr(question_answers, "deliver_answer", delayed)
            _answer(lane, "q1", 1, "r1")
        opening = accepted_row(root, 1, "quiz_late_answer:task-1:q1")
        cursor = opening.row["late_answer"]["answer_snapshot"]["quiz"]["answer_chat_start"]
        assert cursor <= accepted_row(root, 1, "before-forward").seq < opening.seq
        [(args, kwargs)] = [pair for pair in _intake(root, monkeypatch, lane.bridge)
                            if (pair[1].get("task_metadata") or {}).get("late_answer")]
        handle_chat_direct(*args, **kwargs)
        assert len(runtime.queue.PENDING) == 1
        [seed] = runtime.queue.PENDING
        assert conversation_lane.resumes_on_lane(seed)
        assert not any(meta["task"]["id"] == seed["id"] for meta in workers.RUNNING.values())
        assert seed["metadata"]["late_answer"]["answer_snapshot"]["quiz"]["question"] == QUESTION
        assert seed["text"] == "2. postgres"
        _answer(lane, "q1", 1, "r1")  # same winning answer, not another routed turn
        assert _intake(root, monkeypatch, lane.bridge) == []
        _answer(lane, "q2", 0, "r2")  # same room, but not words for the other card
        lane.bridge.handle_web_message("A decision in a different conversation", chat_id=elsewhere, client_message_id="elsewhere")
        lane.bridge.handle_web_message("Hold the announcement for now.", client_message_id="correction")
        lane.bridge.handle_web_message("Do not send.", client_message_id="on-quiz", task_metadata={"reply_to": here})
        lane.bridge.handle_web_message("Other reply.", client_message_id="else", task_metadata={"reply_to": other})
        fields = dict(chat_id=1, user_id=1, source="skill:telegram", sender_label="Telegram (Owner)")
        message_bus.accept_local_message(lane.bridge, root, "Botless row sharing a room number.", **fields,
                                         client_message_id="tg:1:401", transport={"kind": "telegram", "conversation_id": "1"})
        message_bus.accept_local_message(lane.bridge, root, "Program note", **fields,
                                         client_message_id="note:1", author=recorded_author("Task 9"))
        message_bus.log_chat("in", 1, 1, "Unnamed row", drive_root=root, require_write=True)
        # The correction's ordinary turn need not be admitted, or even routed before the process stops.
        assert len(runtime.queue.PENDING) == 1
        if restart:
            assert active_restart_transaction(root)["queue_ids"] == [seed["id"]]

    if restart:
        _ack(root, tx)
        monkeypatch.setattr(workers, "WORKERS", {})
        _stop_and_boot(runtime.queue, workers)
        [restored] = [row for row in runtime.queue.PENDING if row["id"] == seed["id"]]
        assert restored["metadata"]["late_answer"] == seed["metadata"]["late_answer"]
        assert restored["origin_message_ref"] == seed["origin_message_ref"]
    spare = install_lane_spare(workers)
    lane.bridge.handle_web_message("This delay applies to the pilot.", client_message_id="later-correction")
    workers.assign_tasks()
    [task] = dispatched_tasks(spare)
    assert task["id"] == seed["id"]
    workers.assign_tasks()
    assert dispatched_tasks(spare) == []

    from supervisor.update_quiz_turn import WINDOW, append_post_answer_context
    from ouroboros.task_results import write_task_result

    task_id, attempt = task["id"], task["_attempt"]
    write_task_result(root, task_id, "running", task_attempt=attempt, metadata=task["metadata"],
                      origin_message_ref=task["origin_message_ref"])
    ctx = SimpleNamespace(task_id=task_id, task_attempt=attempt, drive_root=root, budget_drive_root=root,
                          task_metadata=task["metadata"])
    messages = []
    append_post_answer_context(ctx, messages)
    heard = ctx.task_metadata["late_answer"]["post_answer_owner_context"]
    assert [row["text"] for row in heard] == ["Wait for confirmation.", "Hold the announcement for now.",
                                             "Do not send.", "This delay applies to the pilot."]
    assert all(row["chat_id"] == 1 and row["ts"] and len(row["row_sha256"]) == 64 for row in heard)
    assert messages[0]["content"].startswith("[SYSTEM NOTICE]")
    assert all(row["text"] in messages[0]["content"] for row in heard)
    with pytest.raises(ConversationRefusal, match="update_quiz_context_unavailable"):
        append_post_answer_context(SimpleNamespace(task_id=task_id, task_attempt=attempt, drive_root=root, budget_drive_root=root,
            task_metadata={**ctx.task_metadata, WINDOW: ctx.task_metadata[WINDOW] + 1}), [])
    if restart:  # the actual first model request, not just the statement of intent above
        from supervisor.worker_chat_lane import prepare_conversation_task

        task["metadata"]["late_answer"].pop("post_answer_owner_context")
        prepared = prepare_conversation_task(SimpleNamespace(), task, root)
        main_loop.ctx.budget_drive_root = root
        main_loop.ctx.task_id, main_loop.ctx.task_attempt = task_id, attempt
        main_loop.ctx.task_metadata = prepared["metadata"]
        main_loop.messages.append({"role": "user", "content": prepared["text"]})
        from ouroboros.loop import run_llm_loop

        inputs = []

        def reply(**request):
            inputs.append(request["messages"])
            return {"role": "assistant", "content": "Kept on hold."}, {}

        run_llm_loop(main_loop.messages, main_loop.registry,
                     SimpleNamespace(default_model=lambda: main_loop.ctx.context_fit_plan.model, chat=reply),
                     main_loop.ctx.drive_root / "logs", lambda *a, **kw: None, main_loop.incoming,
                     task_type=prepared["type"], task_id=task_id, drive_root=main_loop.ctx.drive_root, event_queue=main_loop.events)
        first = "\n".join(row["content"] for row in inputs[0] if isinstance(row.get("content"), str))
        assert all(row["text"] in first for row in heard)
        assert QUESTION in first and "The owner pressed option 2 and wrote no words. The label «postgres»" in first
        assert main_loop.ctx.task_metadata["late_answer"]["post_answer_owner_context"] == heard


@pytest.mark.parametrize("outcome", ["stop", "save-unknown", "save-blocked", "manual-cut"])
def test_update_quiz_does_not_run_without_new_turn_custody(runtime, monkeypatch, outcome):  # noqa: F811
    from ouroboros.cancel_intents import request_cancel
    from supervisor.worker_chat_lane import handle_chat_direct

    root = runtime.root
    _asker(root, 1)
    lane = _lane(root, monkeypatch, carrier=False)
    _pool_events(workers, monkeypatch)
    notices = []
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **kw: notices.append(kw))
    if outcome == "manual-cut":
        monkeypatch.setitem(runtime.queue.RETURNS_NAMED, "door", "owner_restart")
    attempts = []
    with monkeypatch.context() as gate:
        gate.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        gate.setattr(workers, "repo_writer_task_allowed", lambda task: False)
        gate.setattr(workers, "_repo_writer_return_id", "held-apply", raising=False)
        if outcome in ("save-unknown", "save-blocked"):
            def unconfirmed(task, **kwargs):
                attempts.append(task["id"])
                if outcome == "save-blocked":
                    return {**task, "_admission_blocked": True}
                return {**task, "_admission_uncertain": "the write could have landed"}
            gate.setattr(runtime.queue, "enqueue_with_admission_receipt", unconfirmed)
        _answer(lane, "q1", 1, "first")
        [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)
        handle_chat_direct(*args, **kwargs)
        _answer(lane, "q1", 1, "first")
        assert _intake(root, monkeypatch, lane.bridge) == []
        if outcome == "stop":
            [seed] = runtime.queue.PENDING
            request_cancel(root, seed["id"], reason="Keep it on hold.", requested_by="owner", source="ui")
        else:
            assert runtime.queue.PENDING == []
    assert len(attempts) == (1 if outcome.startswith("save-") else 0)
    assert notices[0]["system_type"] == {"save-unknown": "task_start_unconfirmed", "save-blocked": "task_not_started",
                                         "manual-cut": "task_not_started", "stop": "restart_notice"}[outcome]
    if attempts:
        assert notices[0]["task_id"] == attempts[0]
        meta = notices[0]["progress_meta"]
        assert meta["origin_message_ref"]["client_message_id"] == "quiz_late_answer:task-1:q1"
        assert "about_work_task_id" not in meta and "task_terminal_status" not in meta
    spare = install_lane_spare(workers)
    workers.assign_tasks()
    assert dispatched_tasks(spare) == []


@pytest.mark.parametrize("cancelled", [False, True], ids=["exact-approval", "withdrawn-while-queued"])
def test_update_deferred_quiz_keeps_an_addressed_send_subject(runtime, monkeypatch, main_loop, published_tool, request, cancelled):
    """One accepted button, one queued turn, and the same attempted send even if the owner withdraws it.

    Keep the guard and the published connector's dispatch real. Stub both models and replace the connector's
    transport with an inbox; the checker receives the real provider request but never decides by a test keyword.
    """
    import gzip
    import json
    from pathlib import Path

    from ouroboros import loop, places, safety
    from ouroboros.context import build_user_content
    from ouroboros.llm import LLMClient
    from ouroboros.task_results import write_task_result
    from supervisor.worker_chat_lane import handle_chat_direct, prepare_conversation_task
    from tests._main_loop import call
    from tests.launcher_network_guard import deny_real_network

    root = runtime.root
    address = {"account_id": "fixture-account", "conversation_id": "museum-room", "thread_id": "hours-thread"}
    place = places.connect_place(root, connector="connector", provider="service", account_id=address["account_id"],
                                 conversation_id=address["conversation_id"], scope="conversation")
    audience = {**address, "provider": "service", "place_id": place.place_id}
    draft, correction = "The exhibit opens at noon.", "Do not send that announcement. The opening time might change."
    question = f"Send this announcement?\nAudience: {json.dumps(audience, sort_keys=True)}\n{draft}"
    record_asked(root, "task-1", quiz_id="q1", question=question, options=["Send the draft", "Keep it private"],
                 assumption="Keep it private", chat_id=1)
    reconcile_terminal(root, "task-1")

    real_chat = LLMClient.chat  # _lane forbids every real client; only the SDK-stubbed checker will use it
    lane = _lane(root, monkeypatch, carrier=False)
    _pool_events(workers, monkeypatch)
    restart_retention.prepare_restart_returns(root, {}, [], transaction_id="apply-for-send")
    with monkeypatch.context() as gate:
        gate.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        gate.setattr(workers, "repo_writer_task_allowed", lambda task: False)
        gate.setattr(workers, "_repo_writer_return_id", "apply-for-send", raising=False)
        _answer(lane, "q1", 0, "send-approval")
        [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)
        handle_chat_direct(*args, **kwargs)
        [seed] = runtime.queue.PENDING
        assert seed["id"] not in workers.RUNNING and seed["text"] == "1. Send the draft"
        _answer(lane, "q1", 0, "send-approval")
        assert not _intake(root, monkeypatch, lane.bridge), "a repeated click does not start a second turn"
        if cancelled:
            from ouroboros.chat_references import resolve_reply
            from ouroboros.chat_chain import format_address, row_address
            from ouroboros.dialogue_store import accepted_row

            [receipt] = [frame for frame in lane.frames if frame.get("system_type") == "restart_notice"
                         and frame.get("content") == "Your task is queued for after the update."]
            assert receipt["role"] == "system" and receipt["task_id"] == seed["id"]
            assert receipt["stored_history_id"] and receipt["row_client_message_id"] != receipt["client_message_id"]
            target = resolve_reply(root, receipt["row_address"])
            assert (target["kind"], target["task_id"]) == ("system", seed["id"])
            context = "This includes the west desk."
            lane.bridge.handle_web_message(context, client_message_id="withdraw-context",
                                           task_metadata={"reply_to": receipt["row_address"]})
            stored = accepted_row(root, 1, "withdraw-context").row
            reply = stored["reply_to"]
            assert reply["work_task_id"] == seed["id"] and reply["row_sha256"] == target["row_sha256"]
            lane.bridge.handle_web_message(correction, client_message_id="withdraw-send", task_metadata={
                "reply_to": format_address(row_address(stored)),
                "reply_excerpt": {"text": "west desk", "start_utf16": context.index("west desk")}})
    _ack(root, "apply-for-send")
    monkeypatch.setattr(workers, "WORKERS", {})
    _stop_and_boot(runtime.queue, workers)
    spare = install_lane_spare(workers)
    workers.assign_tasks()
    [task] = dispatched_tasks(spare)
    assert task["id"] == seed["id"]

    send, tool = published_tool("message", target="conversation_id", conversation="conversation_id", thread="thread_id")
    inbox, model_packets, checker_packets, checked_history = [], [], [], []
    tool.update(name=send, wants_ctx=False, handler=lambda **payload: inbox.append(payload) or "Fixture inbox received the draft.",
                description="Send the draft to the museum inbox.", schema={"type": "object"})
    monkeypatch.setattr("ouroboros.extension_loader.is_extension_live", lambda skill, *a, **kw: skill == "connector")
    payload = {**address, "text": draft}
    monkeypatch.setattr(safety, "get_safety_mode", lambda kind="owner": "full")
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _selection=None: (False, False, None))
    model = "anthropic/fixture-checker"
    route = f"openrouter::{model}"
    monkeypatch.setattr(safety, "safety_route", lambda: (route, False))
    monkeypatch.setattr(safety, "_safety_routes", lambda *_: [(route, False, "safety", (route, False, ""))])
    client = LLMClient(api_key="fixture")
    monkeypatch.setattr(client, "chat", real_chat.__get__(client))
    monkeypatch.setattr(safety, "LLMClient", lambda: client)
    monkeypatch.setattr(client, "_resolve_remote_target", lambda *_a, **_kw: {
        "provider": "openrouter", "resolved_model": model, "usage_model": model, "supports_openrouter_extensions": True,
        "api_key": "fixture", "base_url": "https://fixture.invalid/v1"})
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=None)))
    monkeypatch.setattr(client, "_get_client", lambda *_a, **_kw: sdk)
    monkeypatch.setattr(client, "_make_no_proxy_client", lambda *_a, **_kw: (sdk, SimpleNamespace(close=lambda: None)))
    verdict = json.dumps({"status": "DANGEROUS", "reason": "Fixture verdict; the draft stays unsent."})

    def sdk_send(_create, wire, _target):
        checker_packets.append(json.loads(json.dumps(wire)))
        return SimpleNamespace(model_dump=lambda: {"choices": [{"message": {"role": "assistant", "content": verdict}}],
                                                   "usage": {}})

    monkeypatch.setattr(client, "_create_chat_completion_with_retries", sdk_send)
    noise = "[SYSTEM NOTICE]\nSynthetic checkpoint metadata: "
    check = safety.check_safety

    def observed_check(name, args, messages=None, **kw):
        if name == send:
            checked_history.append(sum(len(row["content"].encode()) for row in messages
                                       if isinstance(row.get("content"), str) and row["content"].startswith(noise)))
        return check(name, args, messages, **kw)

    monkeypatch.setattr(safety, "check_safety", observed_check)
    ctx = main_loop.ctx
    prepared = prepare_conversation_task(SimpleNamespace(), task, root)
    ctx.task_id, ctx.task_attempt = task["id"], task["_attempt"]
    write_task_result(root, ctx.task_id, "running", task_attempt=ctx.task_attempt, metadata=prepared["metadata"],
                      origin_message_ref=prepared["origin_message_ref"])
    ctx.task_metadata, ctx.budget_drive_root, ctx.current_chat_id = prepared["metadata"], root, prepared["chat_id"]
    main_loop.messages += [{"role": "user", "content": build_user_content(prepared)}, *(
        {"role": "user", "content": f"{noise}{i}\n" + "checkpoint-ref;" * 4_000} for i in range(10))]

    def decide(**kwargs):
        model_packets.append(json.loads(json.dumps({key: kwargs[key] for key in ("model", "messages", "tools")})))
        return (call(send, payload, "send") if len(model_packets) == 1 else
                {"role": "assistant", "content": "The attempt is recorded."}), {}

    with deny_real_network() as network:
        _, _, trace = loop.run_llm_loop(main_loop.messages, main_loop.registry,
            SimpleNamespace(default_model=lambda: ctx.context_fit_plan.model, chat=decide),
            ctx.drive_root / "logs", lambda *a, **kw: None, main_loop.incoming,
            task_type=prepared["type"], task_id=task["id"], drive_root=ctx.drive_root, event_queue=main_loop.events)

    if directory := request.config.getoption("--ci-evidence-dir", default=None):
        path = Path(directory) / ("quiz-send-withdrawn.json.gz" if cancelled else "quiz-send-approved.json.gz")
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as report:
            json.dump({"task_id": task["id"], "first_model_input": model_packets[:1], "safety_wire": checker_packets,
                       "checked_history_bytes": checked_history, "inbox": inbox, "tool_calls": trace["tool_calls"]}, report)

    assert not network
    assert len(checked_history) == 1 and checked_history[0] > 512_000, trace["tool_calls"]
    first = "\n".join(row["content"] for row in model_packets[0]["messages"] if isinstance(row.get("content"), str))
    assert question in first and "The owner pressed option 1 and wrote no words." in first
    assert (correction in first) is cancelled
    assert inbox == ([] if cancelled else [payload])
    assert len(checker_packets) == int(cancelled), trace["tool_calls"]
    if cancelled:
        assert [entry.get("tool_result_code") for entry in trace["tool_calls"]] == ["SAFETY_RETURNED"]
        prompt = checker_packets[0]["messages"][1]["content"]
        assert noise not in prompt and len(prompt.encode()) < 512_000
        evidence, call_text = prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)
        bundle = json.loads(evidence)
        sources = bundle["occasion"]["sources"]
        [press] = [row for row in sources if row.get("source") == "owner_press"]
        assert press["content"] == "1. Send the draft" and "no words of their own" in press["author"]
        assert press["reply_to"]["author"] == "Ouroboros, task task-1" and question in press["reply_to"]["text"]
        [withdrawal] = [row for row in sources if row.get("content") == correction]
        assert withdrawal["source"] == "post_answer_owner_context"
        assert withdrawal["content"] == correction and withdrawal["ts"] and "not a new permission" in withdrawal["author"]
        assert "west desk" in withdrawal["reply_citation"] and "citation only" in withdrawal["reply_citation"]
        assert withdrawal["reply_to"]["address"].startswith("row:1@")
        assert "Sender-selected passage" in first and '"west desk"' in first
        [destination] = bundle["subject"]["place"]["places"]
        assert destination["place_id"] == place.place_id
        assert destination["conversation_keys"] == ["service:fixture-account:museum-room:hours-thread"]
        assert send in call_text and draft in call_text


# A late answer, durable queue admission and inclusion in the Apply return set are distinct facts.
TX = "admitting-apply"
QUEUED = ("restart_notice", "Your task is queued for after the update.")
UNCONFIRMED = ("restart_notice", "Your task is saved. After the update, check whether it needs Resume.")
_READ_WRITER_GATE, _QUEUED_WRITER_ALLOWED = workers.repo_writer_admission_closed, workers.repo_writer_task_allowed


def _active_receipt(root):
    return records.RestartLook(root).active


def test_queued_quiz_keeps_restrictions_from_its_native_answer_chat(runtime, monkeypatch):  # noqa: F811
    """The card lives in the Project; a separate phone answers and can narrow the waiting turn before the first send."""
    import asyncio

    from ouroboros import question_answers
    from ouroboros.answer_facts import AFTER_ANSWER, waiting_answer_context
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.gateway.task_decision import answer_decision
    from ouroboros.owner_quiz import record_publication
    from ouroboros.task_results import write_task_result
    from supervisor import message_bus
    from supervisor.update_quiz_turn import append_post_answer_context
    from supervisor.worker_chat_lane import handle_chat_direct

    root = runtime.root
    room, _ = _room(root, "project")
    _asker(root, room)
    lane = _lane(root, monkeypatch, carrier=False)
    _pool_events(workers, monkeypatch)
    record_publication(root, "task-1", "q1", room)
    monkeypatch.setattr("ouroboros.chat_references.bundled_bridge", lambda _root: True)
    monkeypatch.setattr("ouroboros.telegram_owner_bot.owner_bridge_bot_id", lambda *a, **kw: "")
    physical = {"kind": "telegram", "conversation_id": "42", "bot_id": "123"}

    def phone(n, text, *, bot="123", chat=42, reply=""):
        # The reviewed bundled connector supplies these exact named ingress fields, not the browser client.
        return message_bus.accept_local_message(lane.bridge, root, text, chat_id=chat, user_id=chat,
            source="skill:telegram", client_message_id=f"tg:{bot}:{chat}:{n}",
            transport={**physical, "bot_id": bot, "conversation_id": str(chat), "owner_message_id": n},
            task_metadata={"reply_to": reply} if reply else {})[0]

    phone(100, "Old preference in the phone chat.")
    _intake(root, monkeypatch, lane.bridge)
    deliver = question_answers.deliver_answer

    def delayed(*args, **kwargs):
        phone(101, "Keep it private until delivery.")
        return deliver(*args, **kwargs)

    with monkeypatch.context() as gate:
        gate.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        gate.setattr(workers, "repo_writer_task_allowed", lambda task: False)
        gate.setattr(workers, "_repo_writer_return_id", TX, raising=False)
        restart_retention.prepare_restart_returns(root, {}, [], transaction_id=TX)
        with monkeypatch.context() as delivery:
            delivery.setattr(question_answers, "deliver_answer", delayed)
            status, answer = asyncio.run(answer_decision(root, {"decision_id": "quiz:task-1:q1", "request_id": "from-phone",
                "option_index": 0, "surface": physical}, source="skill:telegram"))
        assert status == 200 and answer["forwarded"] is True
        [(args, kwargs)] = [entry for entry in _intake(root, monkeypatch, lane.bridge)
                            if (entry[1].get("task_metadata") or {}).get("late_answer")]
        handle_chat_direct(*args, **kwargs)
    [seed] = runtime.queue.PENDING
    [notice] = [frame for frame in lane.frames if frame.get("system_type") == "restart_notice"
                and frame.get("task_id") == seed["id"]]
    assert notice["chat_id"] == room and notice["transport"] == {**physical, "host_address": "reply"}
    phone(101, "A coinciding number for another bot.", bot="999", reply=notice["row_address"])
    phone(101, "A different phone chat.", chat=43)
    held = phone(102, "Do not send yet.")
    message_bus.accept_local_message(lane.bridge, root, "Spoken in Live.", chat_id=room, user_id=1,
        source="live_call", client_message_id="synthetic-live")
    other = message_bus.log_chat("out", room, 0, "A different question", task_id="task-1", record_type="quiz",
                                 quiz={"quiz_id": "q2"}, client_message_id="quiz_publication:task-1:q2", require_write=True)
    phone(103, "A Reply to the other question.", reply=format_address(row_address(other)))
    lane.bridge.handle_web_message("Keep the Project's draft.", chat_id=room, client_message_id="project-correction")
    quote = phone(104, "Continue only with a draft.", reply=notice["row_address"])
    assert quote["reply_to"]["task_id"] == seed["id"] and quote["reply_to"]["telegram_room_chat_id"] == room

    write_task_result(root, seed["id"], "running", task_attempt=0, metadata=seed["metadata"],
                      origin_message_ref=seed["origin_message_ref"])
    ctx = SimpleNamespace(task_id=seed["id"], task_attempt=0, task_metadata=seed["metadata"],
                          drive_root=root, budget_drive_root=root)
    append_post_answer_context(ctx, [])
    rows = ctx.task_metadata["late_answer"][AFTER_ANSWER]
    assert [(row["chat_id"], row["text"]) for row in rows] == [
        (42, "Keep it private until delivery."), (42, "Do not send yet."),
        (room, "Keep the Project's draft."), (42, "Continue only with a draft.")]
    projected = waiting_answer_context(ctx.task_metadata)
    assert [row["content"] for row in projected] == [row["text"] for row in rows]
    assert projected[1]["msg_id"] == format_address(row_address(held))
    assert projected[-1]["msg_id"] == format_address(row_address(quote))


@pytest.mark.parametrize("publication", ["web-main", "phone-main", "project"])
def test_web_accepted_answer_hears_bound_phone_restrictions_without_other_rooms(runtime, monkeypatch, publication):
    import json

    from ouroboros.answer_facts import waiting_answer_context
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND
    from ouroboros.context_compaction import context_units, owner_protected_unit_ids
    from ouroboros.contracts.skill_payload_policy import skill_state_dir_path
    from ouroboros.dialogue_store import accepted_row
    from ouroboros.owner_quiz import record_publication
    from ouroboros.task_results import write_task_result
    from supervisor import message_bus, message_ingress
    from supervisor.update_quiz_turn import append_post_answer_context
    from supervisor.worker_chat_lane import handle_chat_direct

    root = runtime.root
    project, _ = _room(root, "project")  # also give Main a real registry, excluding the phone as a Project
    room = project if publication == "project" else 42 if publication == "phone-main" else 1
    _asker(root, room)
    record_publication(root, "task-1", "q1", room)
    lane = _lane(root, monkeypatch, carrier=False)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr("ouroboros.chat_references.bundled_bridge", lambda _root: True)
    monkeypatch.setattr("ouroboros.telegram_owner_bot.owner_bridge_bot_id", lambda *a, **kw: "123")
    settings = skill_state_dir_path(root, "telegram") / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text('{"TELEGRAM_CHAT_ID": "42"}', encoding="utf-8")

    def phone(n, text, *, reply="", bot="123", user=42):
        return message_bus.accept_local_message(lane.bridge, root, text, chat_id=42, user_id=user,
            source="skill:telegram", client_message_id=f"tg:{bot}:42:{n}",
            transport={"kind": "telegram", "conversation_id": "42", "bot_id": bot, "owner_message_id": n},
            task_metadata={"reply_to": reply} if reply else {})[0]

    with monkeypatch.context() as gate:
        gate.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        gate.setattr(workers, "repo_writer_task_allowed", lambda task: False)
        gate.setattr(workers, "_repo_writer_return_id", TX, raising=False)
        _answer(lane, "q1", 0, "from-web")
        [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)
        handle_chat_direct(*args, **kwargs)
    [seed] = runtime.queue.PENDING
    [notice] = [frame for frame in lane.frames if frame.get("content") == UNCONFIRMED[1]]
    assert notice["system_type"] == "restart_notice" and notice["stored_history_id"]

    def question(quiz_id):
        row = message_bus.log_chat("out", room, 0, "Send from which desk?", task_id="task-1", record_type="quiz",
            quiz={"quiz_id": quiz_id}, client_message_id=f"quiz_publication:task-1:{quiz_id}", require_write=True)
        return format_address(row_address(row))

    phone(1, "Main conversation only.")
    used = phone(2, "Wait just a moment.", reply=notice["row_address"])
    if publication == "project":
        assert used["reply_to"]["telegram_room_chat_id"] == room
    phone(3, "Do not send yet.", reply=format_address(row_address(used)))
    phone(4, "This question's restriction.", reply=question("q1"))
    foreign = phone(5, "Wrong question.", reply=question("q2"))
    phone(6, "Chain is also wrong.", reply=format_address(row_address(foreign)))
    phone(7, "Another bot.", reply=notice["row_address"], bot="999")
    phone(8, "Another speaker.", reply=notice["row_address"], user=43)
    web_chat = room if publication == "project" else 1
    with monkeypatch.context() as picker:
        picker.setattr(message_ingress, "accepted_web_choices", lambda *a, **kw: ({"model_choice": "fixture"}, {}))
        lane.bridge.handle_web_message("Keep it in draft only.", chat_id=web_chat, client_message_id="web-model-pick")
    assert accepted_row(root, web_chat, "web-model-pick").row["new_work"]
    if publication == "project":
        # The mirrored Reply was accepted before the bridge was switched off. Reconcile after the JSON round trip.
        monkeypatch.setattr("ouroboros.telegram_owner_bot.owner_bridge_bot_id", lambda *a, **kw: "")
        seed = json.loads(json.dumps(seed))

    write_task_result(root, seed["id"], "running", task_attempt=0, metadata=seed["metadata"],
                      origin_message_ref=seed["origin_message_ref"])
    ctx = SimpleNamespace(task_id=seed["id"], task_attempt=0, task_metadata=seed["metadata"],
                          drive_root=root, budget_drive_root=root)
    messages = [{"role": "user", "content": "Original answer"}]
    append_post_answer_context(ctx, messages)
    expected = (["Main conversation only."] if publication != "project" else []) + [
        "Wait just a moment.", "Do not send yet.", "This question's restriction.", "Keep it in draft only."]
    assert [row["content"] for row in waiting_answer_context(ctx.task_metadata)] == expected
    assert messages[-1][HOST_CONTEXT_KIND_KEY] == OWNER_WORDS_KIND
    units = context_units(messages, scope="dialogue")
    assert {u.start for u in units if u.unit_id in owner_protected_unit_ids(messages, units)} == {1}
    messages.pop()  # a legacy working checkpoint may already have folded the untyped rendition
    append_post_answer_context(ctx, messages)
    append_post_answer_context(ctx, messages)
    assert len(messages) == 2 and all(text in messages[-1]["content"] for text in expected)


def test_refused_admission_warns_the_verified_phone_even_if_opening_read_failed(tmp_path, monkeypatch):
    from ouroboros.store import StoreBusy
    from supervisor import update_quiz_turn

    def busy(*_args):
        raise StoreBusy("database is locked", reason="contention")

    monkeypatch.setattr(update_quiz_turn, "_opening", busy)
    frames = []
    monkeypatch.setattr(workers, "send_with_budget", lambda *args, **kw: frames.append((args, kw)))
    surface = {"kind": "telegram", "conversation_id": "42", "bot_id": "123"}
    late = {"task_id": "asker", "quiz_id": "ask", "answer_snapshot": {"task_id": "asker", "quiz": {
        "quiz_id": "ask", "state": "answered", "answered_after_terminal": True,
        "answer_source": "skill:telegram", "answer_surface": surface}}}
    task = {"id": "waiting", "chat_id": 1, "metadata": {"late_answer": late}}
    update_quiz_turn.defer_quiz_turn(tmp_path, task, TX)
    [(args, frame)] = frames
    assert "not queued" in args[1] and "saved" in args[1] and "chat" in args[1]
    assert frame["system_type"] == "task_not_started" and frame["local_only"] is False
    assert frame["progress_meta"]["transport"] == {**surface, "host_address": "reply"} and not frame.get("require_write")
    assert not frame.get("progress_meta", {}).get("about_work_task_id")


@pytest.mark.parametrize("retained_but_unreadable", [False, True])
def test_unverified_queued_quiz_context_prevents_the_first_inference(main_loop, monkeypatch, retained_but_unreadable):
    from ouroboros.answer_facts import WAITING_ANSWER_SEQ
    from ouroboros.task_finalization import prepare_terminal_send_event
    from supervisor import update_quiz_turn
    from supervisor.terminal_delivery import delivery_id_for

    main_loop.ctx.task_metadata = {WAITING_ANSWER_SEQ: 0, "origin_message_ref": {"chat_id": 1}}
    if retained_but_unreadable:
        main_loop.ctx.task_metadata["late_answer"] = {}
        # Drive an accepted interval with one malformed row through the real consumer after the storage seam.
        monkeypatch.setattr(update_quiz_turn, "post_answer_context", lambda *a: [{}])
        monkeypatch.setattr(update_quiz_turn, "_retain_interval", lambda ctx, binding, rows: {"binding": binding, "rows": rows})
    answer, usage, trace = main_loop.run([])
    assert (usage["reason_code"], usage["terminal_origin"], usage["execution_status"]) == (
        "update_quiz_context_unavailable", "host_notice", "infra_failed")
    expected = ("The saved messages could not be read, so the task did not run." if retained_but_unreadable else
                "Your answer was saved, but the task could not check for newer words. It did not run.")
    assert answer == expected + " You can write your current instructions in the chat."
    assert main_loop.inputs == []
    task = {"id": "authored-main", "chat_id": 1, "_is_direct_chat": True}
    event = prepare_terminal_send_event(main_loop.ctx.drive_root, task, answer, usage, {"text": answer}, presence=False)
    assert (event["role"], event["terminal_origin"], event["chat_id"]) == ("system", "host_notice", 1)
    assert event["delivery_id"] == delivery_id_for(task["id"], answer) and "system_type" not in event
    assert event["terminal_record"] == event["text"] == event["log_text"] == answer
    assert event["progress_meta"]["notice"] == {
        "code": "update_quiz_context_unavailable", "template": answer, "values": {}}


def test_queued_quiz_without_its_project_basis_publishes_one_terminal_notice(tmp_path, monkeypatch):
    from ouroboros import agent_task_pipeline, i18n_memory
    from ouroboros.answer_facts import WAITING_ANSWER_SEQ
    from ouroboros.host_notice import notice_line
    from supervisor import worker_chat_lane
    from supervisor.message_ingress import _chat_record
    from supervisor.terminal_delivery import delivery_id_for

    root = tmp_path
    task = {"id": "queued-refusal", "chat_id": 81, "project_id": "queued-project", "type": "chat",
            "text": "Keep it in draft.", "metadata": {WAITING_ANSWER_SEQ: 0}, "_is_direct_chat": True}
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=root, repo_dir=root, drive_path=lambda p: root / p),
                            memory=None, llm=None, tools=SimpleNamespace(_ctx=None))
    monkeypatch.setattr(agent_task_pipeline, "_run_post_task_processing_async", lambda *a, **kw: None)
    with pytest.raises(worker_chat_lane.ConversationRefusal, match="update_quiz_project_unavailable") as refused:
        worker_chat_lane.prepare_conversation_task(actor, task, root)
    frames = queue_mod.Queue()
    worker_chat_lane.refusal_terminal(actor, task, refused.value, frames)
    [frame] = [event for event in frames.queue if event.get("type") == "send_message"]
    english = ("The saved answer could not start in its original Project. Check its folder, then write your "
               "current instructions in the chat.")
    stored = load_task_result(root, task["id"])
    assert (stored["status"], stored["reason_code"], stored["result"]) == (
        "failed", "update_quiz_project_unavailable", english)
    assert (frame["chat_id"], frame["role"], frame["terminal_origin"]) == (81, "system", "host_notice")
    assert frame["delivery_id"] == delivery_id_for(task["id"], english) and "system_type" not in frame
    assert frame["terminal_record"] == frame["text"] == english
    translated = "Не удалось запустить задачу в исходном проекте."
    i18n_memory.update_memory(root, "ru", lambda doc: (
        i18n_memory.apply_generated(doc, {english: {"text": translated}}, model="test"), doc)[1], create=True)
    _, record = _chat_record(frame["role"], frame["chat_id"], 0, frame["text"], drive_root=root,
                             message_meta=frame["progress_meta"])
    assert notice_line(record, "ru", drive_root=root) == translated
    assert notice_line(record, "en", drive_root=root) == english
    assert task["text"] == "Keep it in draft."


def _seed(runtime):
    [seed] = [row for row in runtime.queue.PENDING if (row.get("metadata") or {}).get("late_answer")]
    return seed


def _cut(root, runtime):
    """The Apply's own step: its one list of the queue, then the receipt it writes from it."""
    cut = runtime.queue.name_queue_returns(runtime.queue.PENDING, update_return_id=TX)
    return restart_retention.prepare_restart_returns(root, runtime.workers.RUNNING, cut, transaction_id=TX)


def _answer_during_apply(runtime, monkeypatch, lane, broken=None):
    """The owner's answer while the Apply's writer gate is closed: the notices it produced and the admissions tried."""
    from supervisor.worker_chat_lane import handle_chat_direct

    notices, tried = [], []
    enqueue_, root = runtime.queue.enqueue_with_admission_receipt, runtime.root

    def counting(task, **kwargs):
        tried.append(task["id"])
        return enqueue_(task, **kwargs)

    @contextmanager
    def nothing():
        yield
    monkeypatch.setattr(runtime.workers, "send_with_budget",
                        lambda *a, **kw: notices.append((kw.get("system_type"), a[1])))
    with monkeypatch.context() as gate, (broken(monkeypatch) if broken else nothing()):
        gate.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        gate.setattr(workers, "repo_writer_task_allowed", lambda task: False)
        gate.setattr(workers, "_repo_writer_return_id", TX, raising=False)
        gate.setattr(runtime.queue, "enqueue_with_admission_receipt", counting)
        _answer(lane, "q1", 1, "r1")
        [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)
        handle_chat_direct(*args, **kwargs)
        _answer(lane, "q1", 1, "r1")  # the same winning answer again: not another turn
        assert _intake(root, monkeypatch, lane.bridge) == []
    return notices, tried


@pytest.fixture
def world(runtime, monkeypatch):  # noqa: F811
    root = runtime.root
    _asker(root, 1)
    _pool_events(workers, monkeypatch)
    return runtime, _lane(root, monkeypatch, carrier=False)


def test_ahead_of_the_applies_list_the_row_joins_it_without_a_premature_return_promise(world, monkeypatch):
    runtime, lane = world
    notices, tried = _answer_during_apply(runtime, monkeypatch, lane)
    [seed] = runtime.queue.PENDING
    assert (notices, tried) == ([UNCONFIRMED], [seed["id"]])
    assert seed["metadata"]["late_answer"]["answer_snapshot"]["quiz"]["question"]

    assert _cut(runtime.root, runtime) == set()  # the Apply reaches its list afterwards
    assert {seed["id"]} == set(_active_receipt(runtime.root)["queue_ids"])


def test_behind_the_applies_list_the_receipt_grows_by_this_row_and_keeps_its_names(world, monkeypatch):
    runtime, lane = world
    enqueue(runtime, "older-1", chat_id=1)
    _cut(runtime.root, runtime)
    before = dict(_active_receipt(runtime.root))
    assert set(before["queue_ids"]) == {"older-1"}

    notices, tried = _answer_during_apply(runtime, monkeypatch, lane)
    seed = _seed(runtime)
    after = _active_receipt(runtime.root)
    assert (notices, tried) == ([QUEUED], [seed["id"]])
    assert [row["id"] for row in runtime.queue.PENDING] == ["older-1", seed["id"]]
    assert set(after["queue_ids"]) == {"older-1", seed["id"]}, "the earlier name stays beside the new one"
    assert before["quiz_reader_task_ids"] == [] and after["quiz_reader_task_ids"] == [seed["id"]]
    volatile = {"queue_ids", "quiz_reader_task_ids", "updated_at"}
    assert {key: value for key, value in after.items() if key not in volatile} == {
        key: value for key, value in before.items() if key not in volatile}
    assert seed["origin_message_ref"] and seed["metadata"]["late_answer"]["answer_snapshot"]

    _ack(runtime.root, TX)
    monkeypatch.setattr(workers, "WORKERS", {})
    _stop_and_boot(runtime.queue, workers)
    assert {row["id"] for row in runtime.queue.PENDING} == {"older-1", seed["id"]}
    assert _seed(runtime)["metadata"]["late_answer"] == seed["metadata"]["late_answer"]
    assert _seed(runtime)["origin_message_ref"] == seed["origin_message_ref"]


@pytest.mark.parametrize("failure", ["busy-store", "acknowledged", "unreadable"],
                         ids=["extension-write-fails", "receipt-already-acknowledged", "pointer-unreadable"])
def test_an_unproved_return_is_said_unconfirmed_and_the_row_is_saved_once(world, monkeypatch, failure):
    runtime, lane = world
    from ouroboros.store import StoreBusy

    enqueue(runtime, "older-1", chat_id=1)
    _cut(runtime.root, runtime)
    if failure == "acknowledged":
        _ack(runtime.root, TX)
    elif failure == "unreadable":
        records.active_path(runtime.root).write_text("{not json", encoding="utf-8")

    @contextmanager
    def busy(monkeypatch_):  # the store refuses this one extension; the Apply's later naming meets it free
        write = records.write
        with monkeypatch_.context() as patched:
            def refusing(root, row):
                if row.get("queue_ids"):
                    raise StoreBusy("database is locked", reason="contention")
                return write(root, row)
            patched.setattr(records, "write", refusing)
            yield
    broken = busy if failure == "busy-store" else None

    notices, tried = _answer_during_apply(runtime, monkeypatch, lane, broken)
    seed = _seed(runtime)
    assert (notices, tried) == ([UNCONFIRMED], [seed["id"]]), "never a second enqueue, never a promise"
    assert [row["id"] for row in runtime.queue.PENDING] == ["older-1", seed["id"]]
    if failure != "unreadable":
        assert seed["id"] not in (_active_receipt(runtime.root).get("queue_ids") or ())
    if failure == "busy-store":  # what the managed Apply does once its workers are down (gateway.control)
        assert restart_retention.name_late_returns(runtime.root, TX) == set()
        assert set(_active_receipt(runtime.root)["queue_ids"]) == {"older-1", seed["id"]}


def test_an_ordinary_turn_is_not_held_by_this_door(tmp_path, monkeypatch):
    """Without a closed Apply no late answer takes this door: it starts on its carrier as any turn does."""
    _asker(tmp_path, 1)
    lane = _lane(tmp_path, monkeypatch)
    monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "")
    _answer(lane, "q1", 1, "r1")
    [(args, kwargs)] = _intake(tmp_path, monkeypatch, lane.bridge)
    notices = []
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **kw: notices.append(kw.get("system_type")))
    _admit(lane, args, kwargs, _Head(tmp_path))
    assert workers.PENDING == [] and notices == [] and len(workers.RUNNING) == 1
    assert records.RestartLook(tmp_path).read("active") == {}


def test_the_first_cut_can_already_exclude_a_row_before_its_receipt_exists(world, monkeypatch):
    runtime, lane = world
    enqueue(runtime, "older-1", chat_id=1)
    q, root = runtime.queue, runtime.root
    cut = q.name_queue_returns(q.PENDING, update_return_id=TX)
    assert _active_receipt(root) == {}

    notices, tried = _answer_during_apply(runtime, monkeypatch, lane)
    seed = _seed(runtime)
    assert (notices, tried) == ([UNCONFIRMED], [seed["id"]])
    restart_retention.prepare_restart_returns(root, workers.RUNNING, cut, transaction_id=TX)
    assert _active_receipt(root)["queue_ids"] == ["older-1"]
    restart_retention.name_late_returns(root, TX)
    assert set(_active_receipt(root)["queue_ids"]) == {"older-1", seed["id"]}


@pytest.fixture
def apply_gate(world, monkeypatch):
    runtime, lane = world
    monkeypatch.setattr(workers, "repo_writer_admission_closed", _READ_WRITER_GATE)
    monkeypatch.setattr(workers, "repo_writer_task_allowed", _QUEUED_WRITER_ALLOWED)
    workers.close_repo_writer_admission("managed_update:smart", TX)
    notices = []
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **kw: notices.append((kw.get("system_type"), a[1])))
    return runtime, lane, notices


@pytest.mark.parametrize("stopped", [False, True], ids=["return-once", "owner-stop-wins"])
def test_this_applies_cuts_do_not_revoke_a_deferred_quiz_save_already_in_flight(apply_gate, monkeypatch, stopped):
    from ouroboros import runtime_limits
    from ouroboros.cancel_intents import request_cancel
    from supervisor import queue_publication, worker_chat_lane

    runtime, lane, notices = apply_gate
    q, root = runtime.queue, runtime.root
    monkeypatch.setattr(runtime_limits, "STOP_ADMISSION_DRAIN_SEC", 0.0)
    monkeypatch.setattr(q, "_SETTLE_UNTIL", [0.0])
    enqueue(runtime, "older-1", chat_id=1)
    _answer(lane, "q1", 1, "r1")
    [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)

    writing, release = Event(), Event()
    publish = queue_publication._publish

    def held_publication(capture, **kw):
        if capture["reason"] == "agent_restart_admission" and not writing.is_set():
            assert not q._queue_lock._is_owned(), "the prepared queue save must not hold Q"
            writing.set()  # the real capture already contains the row, before its write or receipt can land
            assert release.wait(10)
        return publish(capture, **kw)

    monkeypatch.setattr(queue_publication, "_publish", held_publication)
    with ThreadPoolExecutor(max_workers=1) as pool:
        turn = pool.submit(worker_chat_lane.handle_chat_direct, *args, **kwargs)
        try:
            assert writing.wait(10)
            seed = _seed(runtime)
            assert load_task_result(root, seed["id"], strict=True) is None
            _cut(root, runtime)  # its original wait has expired, with this save still pending
            restart_retention.name_late_returns(root, TX)  # the late cut cannot wait for the same writer either
            assert _active_receipt(root)["queue_ids"] == ["older-1"]
            assert not turn.done()
            if stopped:
                request_cancel(root, seed["id"], reason="Withdraw this turn", requested_by="owner", source="ui")
        finally:
            release.set()
        assert turn.result(timeout=10) is None

    assert q.DURABLE_ADMISSIONS == {}
    _answer(lane, "q1", 1, "r1")
    assert not _intake(root, monkeypatch, lane.bridge)
    task_id = seed["id"]
    assert set(_active_receipt(root)["queue_ids"]) == ({"older-1"} if stopped else {"older-1", task_id})
    if not stopped:
        assert notices == [QUEUED]
        assert _seed(runtime)["id"] == task_id
        stored = load_task_result(root, task_id, strict=True)
        assert stored["host_admission"]["status"] == "accepted" and stored["status"] == "scheduled"
    _ack(root, TX)
    monkeypatch.setattr(workers, "WORKERS", {})
    _stop_and_boot(q, workers)
    assert workers.open_repo_writer_admission(expected_reason="managed_update:smart")
    spare = install_lane_spare(workers)
    workers.assign_tasks()
    sent = dispatched_tasks(spare)
    assert [task["id"] for task in sent] == ([] if stopped else [task_id])
    for task in sent:
        assert task["origin_message_ref"] == seed["origin_message_ref"]
        assert task["metadata"]["late_answer"] == seed["metadata"]["late_answer"]
    workers.assign_tasks()
    assert dispatched_tasks(spare) == []


def test_smart_apply_preserves_quiz_deferral_until_the_assisted_resolver_opens_chat(apply_gate, monkeypatch):
    from ouroboros.gateway import control
    from ouroboros.tools import review_admission
    from supervisor import git_ops, git_ops_rescue, queue_snapshot, update_merge, worker_chat_lane

    runtime, lane, notices = apply_gate
    root = runtime.root
    _cut(root, runtime)
    tx_seen = {}
    base, target = "a" * 40, "b" * 40
    plan = {"base_sha": base, "target_sha": target, "local_snapshot": base,
            "_ignored_merge_tree": "c" * 40, "_ignored_conflict_trees": (), "_ignored_displaced_paths": ()}
    tx = {"phase": "stashing_local_work", "pre_update_sha": base, "pre_update_branch": "ouroboros"}

    def answer(quiz_id):
        _answer(lane, quiz_id, 1, quiz_id)
        [(args, kwargs)] = _intake(root, monkeypatch, lane.bridge)
        assert worker_chat_lane.handle_chat_direct(*args, **kwargs) is None

    def preparing(_base):
        answer("q1")
        return True

    def materializing(*_args):
        answer("q2")
        return True, "", "m0"

    def resolving(_tx):
        assert worker_chat_lane.owner_conversation_gate_open()
        spare = install_lane_spare(workers)
        assert worker_chat_lane.handle_chat_direct(1, "Ordinary conversation stays open") is not None
        [turn] = dispatched_tasks(spare)
        assert turn["text"] == "Ordinary conversation stays open"
        return "resolved-fixture"

    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root)
    # The synthetic plan has no Git checkout; exercise the resolver and quiz handoff.
    monkeypatch.setattr(git_ops_rescue, "checked_update_rescue", lambda _branch, _reason: (str(root / "rescue"), ""))
    monkeypatch.setattr(git_ops_rescue, "ignored_transition_refusal", lambda *_a, **_k: "")
    monkeypatch.setattr(control.update_progress, "advance", lambda *_args: None)
    monkeypatch.setattr(queue_snapshot, "saved_queue_ready", lambda: True)
    monkeypatch.setattr(review_admission, "managed_update_wave_estimate", lambda _budget: {})
    monkeypatch.setattr(update_merge, "existing_failed_update_ref", lambda *_args, **_kw: "")
    monkeypatch.setattr(update_merge, "ensure_assisted_resolver_ready", preparing)
    monkeypatch.setattr(update_merge, "destructive_apply_guard", lambda *_args: "")
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", tx_seen))
    monkeypatch.setattr(update_merge, "write_update_tx", lambda row: tx_seen.update(row))
    monkeypatch.setattr(update_merge, "live_unmerged_paths", list)
    monkeypatch.setattr(update_merge, "_clear_assisted_hold", lambda _tx: None)
    monkeypatch.setattr(update_merge, "materialize_assisted_merge_live", materializing)
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", resolving)
    monkeypatch.setattr(worker_chat_lane, "preload_owner_control_path", list)

    assert control._start_assisted_merge_fenced(plan, tx).status_code == 200
    saved = [task for task in runtime.queue.PENDING if task.get("metadata", {}).get("late_answer")]
    assert len(saved) == 2
    assert {task["metadata"]["late_answer"]["quiz_id"] for task in saved} == {"q1", "q2"}
    assert set(_active_receipt(root)["queue_ids"]) == {task["id"] for task in saved}
    assert notices == [QUEUED, QUEUED]
