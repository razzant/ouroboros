"""A work's origin changes nothing about waiting for its model: an owner's chat turn, a correspondent's and queued
work ride out the same outage in the same steps and words, and only their own rails (a person's deadline, Stop,
budget, Pause) end the wait. Shared fixtures live in ``tests/test_loop_transport_wait.py``.
"""

from __future__ import annotations

import contextlib
import json
import queue
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop_mod
import ouroboros.loop_transport as loop_transport
from ouroboros import reply_wait
from ouroboros.config import get_finalization_grace_sec, get_task_idle_timeout_sec
from ouroboros.loop import run_llm_loop
from ouroboros.model_wait import task_model_wait_scope
from ouroboros.remote_recipients import SEND_REFUSAL
from ouroboros.reply_wait import CONNECTION, REPLY_WAIT_NOTICE_TEMPLATES, Waits
from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION, LANE_PROJECT
from ouroboros.tools.registry import ToolRegistry
from tests.test_loop_transport_wait import (
    _FakeClock,
    _loop_kwargs,
    _read_network_wait_events,
    _transport_failing_call,
)

ENTRY = (
    "🌐 The request did not reach the provider — waiting and "
    "redialing automatically (failed attempts are $0). Stop cancels."
)
RECOVERY = "🌐 Provider connection restored after 1.5 min — resuming."
QUEUED = {"is_direct_chat": False, "task_metadata": {"_execution_owner": {
    "kind": "pooled", "lane": LANE_PROJECT, "executor": EXECUTOR_WORKER}}}
CONVERSATIONS = {
    "chat": {"is_direct_chat": True, "task_metadata": {"_execution_owner": {
        "kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}}},
    "chat of an older record": {"is_direct_chat": True, "task_metadata": {}},  # no carrier facts: it ran in-process
    "messenger": {"is_direct_chat": True, "current_task_type": "presence", "task_metadata": {"_execution_owner": {
        "kind": "presence", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}}},
}


@pytest.fixture(autouse=True)
def _no_spare_route(monkeypatch):
    """These outages meet the primary alone: a chain in the environment that runs the tests would be walked first."""
    for name in ("OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_FALLBACK"):
        monkeypatch.delenv(name, raising=False)


class _NoteRecorder:
    """emit_progress fake honoring the emitter's keyword facts (``OuroborosAgent._emit_progress``)."""

    def __init__(self):
        self.texts = []
        self.incidents = []

    def __call__(self, text, *, incident=None, **_facts):
        self.texts.append(text)
        self.incidents.append(incident)


def _ctx(**flags):
    return SimpleNamespace(**{"task_metadata": {}, "task_attempt": None, **flags})


def _enter(tmp_path, ctx, notes, task_id="t-i"):
    return loop_transport.reconcile_transport_wait(
        None, ctx, msg_present=False, error_kind="transport_unavailable",
        drive_logs=tmp_path, task_id=task_id, model="m", emit_progress=notes,
    )


def _step(episode, tmp_path, tools, notes, task_id="t-i", error_kind="transport_unavailable"):
    return loop_transport.transport_wait_step(
        episode, tools=tools, error_kind=error_kind,
        drive_root=None, drive_logs=tmp_path, task_id=task_id, model="m",
        emit_progress=notes, incoming_messages=None, owner_msg_seen=set(),
    )


def _ride_out(root, monkeypatch, facts, fail_times):
    """One whole loop run through an outage of ``fail_times`` undelivered requests: its answer, wait rows and notes."""
    root.mkdir()
    clock = _FakeClock(monkeypatch)
    fake_call, calls = _transport_failing_call(fail_times=fail_times)
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    for name, value in facts.items():
        setattr(registry._ctx, name, value)
    notes = _NoteRecorder()
    result, usage, _trace = run_llm_loop(**{**_loop_kwargs(root, registry, []), "emit_progress": notes})
    rows = [{key: value for key, value in row.items() if key != "ts"} for row in _read_network_wait_events(root)]
    return SimpleNamespace(result=result, reason=usage.get("reason_code"), calls=calls["n"], waited=sum(clock.sleeps),
                           rows=rows, notes=notes)


def test_an_outage_past_the_silence_window_is_waited_out_alike_whatever_opened_the_work(tmp_path, monkeypatch):
    """21 December 2026: chat-born works of 853 to 1,589 steps ended after 15 minutes of an outage that every queued
    work waited out. The silence window (``OUROBOROS_TASK_IDLE_TIMEOUT_SEC``) dates attention; it ends nobody's wait."""
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")  # the redials are free rounds
    queued = _ride_out(tmp_path / "queued", monkeypatch, QUEUED, 26)
    assert queued.waited > 20 * 60 > get_task_idle_timeout_sec()
    assert [text.split(" after ")[0] for text in queued.notes.texts] == [ENTRY, "🌐 Provider connection restored"]  # nothing repeated
    for number, (origin, facts) in enumerate(CONVERSATIONS.items()):
        turn = _ride_out(tmp_path / f"turn{number}", monkeypatch, facts, 26)
        assert (turn.result, turn.reason, turn.calls) == ("done", None, 27), origin
        assert (turn.rows, turn.notes.texts) == (queued.rows, queued.notes.texts), origin
        assert [turn.rows[0]["phase"], turn.rows[-1]["phase"]] == ["entered", "recovered"]
        assert all("window_remaining_sec" not in row for row in turn.rows)  # nothing bounds it without a deadline
        assert turn.notes.incidents == [None] * len(turn.notes.texts)


ASKED = {"metadata": {"origin_message_ref": {"chat_id": 1}}}  # the owner's door began it
AWAITED = {"their own turn": {**ASKED, "_is_direct_chat": True}, "work it promoted": ASKED}
NOBODY_AWAITS = {"a turn of nobody's": {"_is_direct_chat": True}, "a helper": {**ASKED, "parent_task_id": "root"}}
MESSENGER = {"kind": "telegram", "conversation_id": "42", "bot_id": "123"}  # the bot and chat that took the question
CAUSE = "a provider connection"


def _mark(facts):
    """What a note carries to the chat that asked: its address, proven before the note was written, and the mark."""
    assert not facts or set(facts) <= {"transport", "notice"} and facts["transport"].items() >= {**MESSENGER, "host_address": "reply"}.items()
    return facts and facts["transport"]["reply_wait"]


LOST = {"round_id": "e:round:1", "round": 1, "failure_code": "provider_outcome_unknown", "physical_attempt_id": "lost"}


@contextlib.contextmanager
def _asked(tmp_path, chat=MESSENGER, **task):
    """The work's wait owner, with the chat its reply was asked for in (``reply_wait.ReplyWait.chat``)."""
    with task_model_wait_scope(task={"id": "t", **task}, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
        owner.reply_wait.chat = chat
        yield owner


@pytest.mark.parametrize("fails, whose, chat", [
    (3, "their own turn", MESSENGER), *((7, whose, MESSENGER) for whose in {**AWAITED, **NOBODY_AWAITS}),
    (7, "their own turn", {}), (7, "their own turn", None)])
def test_a_messenger_is_told_once_that_the_awaited_reply_waits_and_once_that_it_is_back(tmp_path, monkeypatch, fails, whose, chat):
    """A messenger hides progress and has no card of the wait. A work whose reply the owner awaits marks the note at which
    its quick redials are spent and the one that the model answers; a break shorter than that marks nothing (that week a
    chat turn's request failed once and went through hundreds of times). Asked for in the app (``{}``), the same notes
    stay ordinary; of a messenger's question whose chat nothing proves (``None``), none is made for it."""
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    with _asked(tmp_path, chat, **{**AWAITED, **NOBODY_AWAITS}[whose]):
        turn = _ride_out(tmp_path / "turn", monkeypatch, CONVERSATIONS["chat"], fails)
    said = list(zip((text.split(" after ")[0] for text in turn.notes.texts), map(_mark, turn.notes.incidents)))
    if fails == 7 and whose in AWAITED and chat is not None:
        assert said == [(ENTRY, None),
                        ("🌐 Still waiting for a provider connection — 1 min elapsed, 4 redials; will resume automatically. "
                         "Next try in 60s.", chat and "entered"),
                        ("🌐 Provider connection restored", chat and "recovered")]
    else:
        assert said == [(ENTRY, None), ("🌐 Provider connection restored", None)]


@pytest.mark.parametrize("lost", [False, True], ids=["nothing lost", "a lost answer"])
@pytest.mark.parametrize("outage", [True, False])
@pytest.mark.parametrize("told", [None, Waits(CONNECTION), Waits("codex")], ids=["nothing", "an outage", "a spent quota"])
def test_a_told_wait_ends_aloud_once_whichever_model_answers(tmp_path, told, outage, lost):
    """A configured route answered: the card says which, and a messenger that heard of the wait hears that it is over. An
    accepted answer says so with no outage open too, and an outage's own note only of an outage. One note says it all: that
    of a lost answer, which says more, ends the told wait too."""
    notes, usage = _NoteRecorder(), {"execution_id": "e", "llm_call_refs": [LOST] if lost else []}
    episode = loop_transport.TransportWaitEpisode(started_monotonic=time.monotonic() - 180, wait_iterations=6) if outage else None
    with _asked(tmp_path) as owner:
        owner.reply_wait.told = told
        for round_idx in (1, 2):
            assert loop_transport.reconcile_transport_wait(
                episode, _ctx(_accumulated_usage=usage), msg_present=True, error_kind="", drive_logs=tmp_path, task_id="t", model="m",
                emit_progress=notes, by_configured_route=True, round_idx=round_idx) is None
    ends = ("1 lost answer; unreported cost remains unknown. Model answered. Resuming." if lost else
            "🌐 Model response received after 3.0 min — resuming." if outage and told == Waits(CONNECTION) else
            REPLY_WAIT_NOTICE_TEMPLATES["answered"])
    assert notes.texts == ([ends] if told or lost else [])
    assert [_mark(facts) for facts in notes.incidents] == ["recovered" if told else None] * len(notes.texts)


@pytest.mark.parametrize("lost", [False, True], ids=["nothing lost", "a lost answer"])
@pytest.mark.parametrize("met", ["at the start", "after a walk that failed", "before a walk that answers"])
def test_a_missing_confirmation_is_asked_of_the_chat_where_the_wait_meets_it_and_once(tmp_path, monkeypatch, met, lost):
    """Only the owner can end this wait: the words that say how reach the messenger at once, whatever was lost before, and no
    later note of the wait repeats them. While a configured route may still answer, nothing is asked."""
    _FakeClock(monkeypatch)
    monkeypatch.setattr("ouroboros.model_wait.owner_awaits_current_call", lambda **_k: True)
    ctx, notes = _ctx(active_model="m", _accumulated_usage={
        "execution_id": "e", "llm_call_refs": [LOST] if lost else [], "_last_llm_error_kind": "transport_unavailable",
        "_last_llm_failure": {"provider_code": SEND_REFUSAL}}), _NoteRecorder()

    def reconcile(episode, answered=False, **walk):
        return loop_transport.reconcile_transport_wait(
            episode, ctx, msg_present=answered, error_kind="" if answered else "transport_unavailable", drive_logs=tmp_path,
            task_id="t-i", model="m", emit_progress=notes, round_idx=1, by_configured_route=answered, **walk)

    with _asked(tmp_path):
        episode = None
        if met != "at the start":
            outage = loop_transport.TransportWaitEpisode(started_monotonic=loop_transport.time.monotonic(), wait_iterations=1)
            episode = reconcile(outage, before_walk=True)
            assert notes.texts == []
        if met == "before a walk that answers":
            reconcile(episode, answered=True)
            assert notes.incidents == [None] * lost  # the lost answer's own note
            return
        for _lap in range(3):
            episode = reconcile(episode)
            assert _step(episode, tmp_path, SimpleNamespace(_ctx=ctx), notes)
    asked, *later = zip(notes.texts, map(_mark, notes.incidents))
    assert asked == (loop_transport.CONSENT_WAIT_WORDS + (" Stop cancels." if met == "at the start" and not lost else ""),
                     "action_required")
    assert [(text.partition(";")[0], facts) for text, facts in later] == [("1 lost answer", None)] * lost


@pytest.mark.parametrize("consent, lost", [(True, False), (False, True), (True, True)],
                         ids=["a confirmation only the owner gives", "lost answers", "both"])
def test_the_line_a_messenger_reads_first_stands_alone(tmp_path, monkeypatch, consent, lost):
    """The earlier notes of the wait stayed on the card, so this one names what to do, or what is being waited for."""
    clock = _FakeClock(monkeypatch)
    monkeypatch.setattr("ouroboros.model_wait.owner_awaits_current_call", lambda **_k: True)
    usage = {"execution_id": "e", "llm_call_refs": [LOST]} if lost else {}
    episode = loop_transport.TransportWaitEpisode(started_monotonic=clock.now - 90, wait_iterations=6, noted_losses=1,
                                                  consent_unconfirmed=consent)
    notes = _NoteRecorder()
    with _asked(tmp_path):
        assert _step(episode, tmp_path, SimpleNamespace(_ctx=_ctx(_accumulated_usage=usage, active_model="m")), notes,
                     error_kind="transport_unavailable" if consent else "provider_outcome_unknown")
    [said] = notes.texts
    assert [_mark(facts) for facts in notes.incidents] == ["action_required" if consent else "entered"]
    assert said.startswith("1 lost answer; " if lost else "🌐 Still waiting for a confirmation to send to its server engine — ")
    assert said.endswith(f" {loop_transport.CONFIRM_SEND_WORDS}." if consent else " Still waiting for the model.")


def test_an_outage_note_that_the_queue_refused_told_nobody_and_is_offered_again_a_minute_later(tmp_path, monkeypatch):
    clock, offered = _FakeClock(monkeypatch), []
    monkeypatch.setattr(reply_wait, "time", loop_transport.time)
    monkeypatch.setattr("ouroboros.model_wait.owner_awaits_current_call", lambda **_k: True)

    def full(_text, *, incident=None, **_facts):
        if incident is not None:
            offered.append(clock.now)
            return len(offered) == 3  # the first two were not enqueued

    episode = loop_transport.TransportWaitEpisode(started_monotonic=clock.now)
    with _asked(tmp_path) as owner:
        for _lap in range(16):
            assert owner.reply_wait.told == (Waits(CONNECTION, CAUSE) if len(offered) == 3 else None)
            assert _step(episode, tmp_path, SimpleNamespace(_ctx=_ctx()), full)
    assert len(offered) == 3 and offered[1] - offered[0] >= 60 and offered[2] - offered[1] >= 60


@pytest.mark.parametrize("met, said", [
    ("cccpppp", ["a provider connection", "the primary provider"]), ("cpcpcpcpcp", ["a provider connection"]),
    ("cceeee", ["a provider connection", "the local Claudexor engine"]), ("cqcqcqq", ["a provider connection", "the model queue"]),
], ids=["another refusal", "by turns", "the engine", "the install's own queue"])
def test_a_told_outage_names_its_next_cause_once_that_one_lasts(tmp_path, monkeypatch, met, said):
    clock, notes = _FakeClock(monkeypatch), _NoteRecorder()
    monkeypatch.setattr(reply_wait, "time", loop_transport.time)
    monkeypatch.setattr("ouroboros.model_wait.owner_awaits_current_call", lambda **_k: True)
    episode = loop_transport.TransportWaitEpisode(started_monotonic=clock.now - 90, wait_iterations=6)
    with _asked(tmp_path):
        for cause in met:  # one try a minute
            episode.wait_cause = "provider_transient" if cause == "p" else "transport_unavailable"
            episode.engine_unanswered = cause == "e"
            monkeypatch.setattr(loop_transport, "capacity_refusal", lambda _usage, full=cause == "q": full)
            assert _step(episode, tmp_path, SimpleNamespace(_ctx=_ctx()), notes)
    told = [text for text, facts in zip(notes.texts, notes.incidents) if facts]
    assert [text.partition("Still waiting for ")[2].partition(" — ")[0] for text in told] == said


@pytest.mark.parametrize("met, lines", [("cpppp", [1, 1, 0, 0, 0]), ("cpP", [1, 1, 0]), ("xccc", [1, 1, 0, 0])],
                         ids=["another refusal that lasts", "then a long pause", "after a confirmation"])
def test_the_app_reads_a_cause_when_it_changes_and_not_again_once_it_lasts(tmp_path, monkeypatch, met, lines):
    """Asked for in the app, an outage's notes are ordinary progress: a change writes one, as ``reconcile_transport_wait``
    dates it, and its lasting another minute or meeting a long pause writes none."""
    clock, notes, written, before = _FakeClock(monkeypatch), _NoteRecorder(), [], met[0]
    monkeypatch.setattr(reply_wait, "time", loop_transport.time)
    monkeypatch.setattr("ouroboros.model_wait.owner_awaits_current_call", lambda **_k: True)
    episode = loop_transport.TransportWaitEpisode(started_monotonic=clock.now - 90, wait_iterations=6)
    with _asked(tmp_path, {}):
        for cause in met:  # one try a minute
            episode.note_due = cause.lower() == "p" != before.lower()
            episode.wait_cause = "provider_transient" if cause.lower() == "p" else "transport_unavailable"
            episode.consent_unconfirmed, before, had = cause == "x", cause, len(notes.texts)
            if cause == "P":
                episode.redial_at = clock.now + 1200
            assert _step(episode, tmp_path, SimpleNamespace(_ctx=_ctx()), notes)
            written.append(len(notes.texts) - had)
    assert written == lines and not any(notes.incidents)


def test_a_long_pause_is_told_at_once_and_an_outage_is_told_once(tmp_path):
    with _asked(tmp_path) as owner:
        told = [owner.reply_wait.on_connection(waited, pause, confirm=False) for waited, pause in ((59, 8), (0, 1200), (0, 1200), (600, 60))]
    assert [_mark(facts) for facts in told] == [None, "entered", None, None]


@pytest.mark.parametrize("deadline_in", [None, 7200, "now"], ids=["no deadline", "a deadline two hours off", "at its deadline"])
def test_a_last_lap_saved_under_the_old_bound_goes_on(tmp_path, monkeypatch, deadline_in):
    """A Pause or a planned restart could save a chat turn's wait in the final lap before its old 15-minute bound. That
    lap was the bound's, never a deadline's: the restored wait keeps redialing. A deadline that now leaves room for no
    other lap keeps the grant spent: one more could be a second paid answer."""
    clock = _FakeClock(monkeypatch)
    saved = {"wait_cause": "transport_unavailable", "interactive": True, "wait_bound_sec": 900.0, "waited_sec": 890.0,
             "wait_iterations": 9, "redials": 9, "final_redial_done": True, "last_redial": True}
    seconds = get_finalization_grace_sec() + 2 if deadline_in == "now" else deadline_in
    metadata = {} if seconds is None else {
        "deadline_at": (datetime.fromtimestamp(loop_transport.time.time(), timezone.utc) + timedelta(seconds=seconds)).isoformat()}
    tools = SimpleNamespace(_ctx=_ctx(is_direct_chat=True, task_metadata=metadata))
    window = loop_transport.dispatch_window(loop_transport.task_deadline_epoch(tools))
    episode = loop_transport.TransportWaitEpisode.resumed(saved, clock.now, time.time(), window)
    notes = _NoteRecorder()
    if deadline_in == "now":
        assert _step(episode, tmp_path, tools, notes) is False
        assert _read_network_wait_events(tmp_path)[-1]["detail"] == "deadline_after_final_redial"
        return
    assert _step(episode, tmp_path, tools, notes) is True
    assert _step(episode, tmp_path, tools, notes) is True
    assert not [row for row in _read_network_wait_events(tmp_path) if row["phase"] == "ended"]
    [said] = notes.texts  # once after the Pause, then nothing new to say
    assert said.startswith("🌐 Still waiting for a provider connection — 15 min elapsed")


@pytest.mark.parametrize(("delay", "said"), [(1800, 1), (30, 0)], ids=["half an hour", "half a minute"])
def test_a_provider_delay_met_after_a_pause_is_said_once(tmp_path, monkeypatch, delay, said):
    """A Pause can cut the round after the refusal and before its wait opens. The Resume opens it, so a person reads
    why nothing moves; a rest no longer than an ordinary lap passes without a word."""
    from ouroboros.failure_classification import interrupted_retry_after

    clock = _FakeClock(monkeypatch)
    usage = {"execution_id": "e", "llm_call_refs": [{
        "round_id": "e:round:1", "llm_call_id": "one", "model": "m", "failure_code": "provider_transient",
        "status_code": 503, "retry_after_until_ts": time.time() + delay}]}
    ctx = _ctx(is_direct_chat=True, active_model="m", active_use_local=False, _accumulated_usage=usage)
    tools, notes = SimpleNamespace(_ctx=ctx), _NoteRecorder()
    limit = SimpleNamespace(accumulated_usage=usage, tools=tools, active_model="m", active_use_local=False, round_idx=1,
                            drive_logs=tmp_path, task_id="t-i")
    episode = interrupted_retry_after(limit, None, {})
    assert _step(episode, tmp_path, tools, notes) is True
    assert sum(clock.sleeps) == pytest.approx(delay, abs=2) and len(notes.texts) == said


def test_a_waiting_work_says_so_by_a_lease_that_keeps_its_place(tmp_path, monkeypatch):
    """All night long the work prepares no reply and is no silence, yet it still counts among the acting: an outage must
    not start the rest of the queue, one process for each queued work."""
    from supervisor.cognitive_operations import _active_operation_progressing, _handle_cognitive_operation
    from supervisor.pool_admission import waits_on_its_process
    from supervisor.task_model_wait import connection_wait

    _FakeClock(monkeypatch)
    events = queue.Queue()
    ctx = _ctx(task_id="t-i", event_queue=events)
    meta = {"attempt": 1, "task": {"id": "t-i"}}
    episode = _enter(tmp_path, ctx, _NoteRecorder())
    assert _step(episode, tmp_path, SimpleNamespace(_ctx=ctx), _NoteRecorder()) is True
    host = SimpleNamespace(RUNNING={"t-i": meta})
    _handle_cognitive_operation(events.get_nowait(), host)
    [lease] = meta["active_operation_leases"].values()
    assert lease["kind"] == "connection_wait" and 0 < lease["until_ts"] - time.time() <= 64.5
    assert _active_operation_progressing(meta, time.time()) and not waits_on_its_process(meta)
    assert connection_wait(meta) == "connection_wait" and not connection_wait(meta, now=lease["until_ts"] + 1)
    loop_transport.settle_wait_mark(ctx, episode)  # an open wait keeps its mark through the redial
    assert list(ctx._in_slot_waits) == [loop_transport.MODEL_WAIT_MARK]  # what a server thread's turn is read by
    loop_transport.settle_wait_mark(ctx, None)
    _handle_cognitive_operation(events.get_nowait(), host)
    assert not meta.get("active_operation_leases") and not ctx._in_slot_waits and not connection_wait(meta)


def test_no_mark_outlives_the_wait_however_it_ends(tmp_path, monkeypatch):
    """A leaf's hold takes the wait over between two requests, and a deadline ends another with its work: neither
    leaves the work marked as waiting for its model."""
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    _FakeClock(monkeypatch)
    failing, calls = _transport_failing_call(fail_times=2)
    registry, seen = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), []

    def call(*args, **kwargs):
        seen.append(dict(getattr(registry._ctx, "_in_slot_waits", None) or {}))
        return failing(*args, **kwargs)

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", call)
    monkeypatch.setattr(loop_mod, "_delegate_hold_latch", lambda *_a, **_k: calls["n"] == 2)
    result, _usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert result == "done" and [list(marks) for marks in seen] == [[], [loop_transport.MODEL_WAIT_MARK], []]

    monkeypatch.setattr(loop_mod, "_delegate_hold_latch", lambda *_a, **_k: False)
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", _transport_failing_call(fail_times=99)[0])
    deadline = datetime.now(timezone.utc) + timedelta(seconds=get_finalization_grace_sec() + 60)
    registry._ctx.task_metadata = {"deadline_at": deadline.isoformat()}
    events = queue.Queue()
    _result, usage, _trace = run_llm_loop(**{**_loop_kwargs(tmp_path, registry, []), "event_queue": events})
    assert usage["reason_code"] == "provider_unavailable" and not registry._ctx._in_slot_waits
    said = [event for event in list(events.queue) if event.get("type") in ("typing_start", "cognitive_operation")]
    assert said[-1]["type"] == "cognitive_operation" and said[-1]["phase"] == "finished", "an ended work re-announces nothing"


def test_direct_turn_mailbox_message_wakes_the_sleep_and_reaches_the_round_top(tmp_path, monkeypatch):
    """A direct turn keeps accepting owner mailbox messages while it waits: the
    episode's wake check sees the message before sleeping, the round top
    delivers it into the transcript, and the free redial carries it. The
    message is written from inside the first failing dispatch, so it lands
    after that round's drain and before the episode's first wait whatever the
    host's speed (a timer raced a cold process's setup)."""
    from ouroboros.owner_mailbox import write_owner_message

    seen = []
    waits = []
    pending = []
    interruptible_wait = loop_transport.interruptible_wait_sleep

    def observe_wait(seconds, wake_check):
        def check_mailbox():
            result = wake_check()
            pending.append(result)
            return result

        woke = interruptible_wait(seconds, check_mailbox)
        waits.append((seconds, woke))
        return woke

    def unexpected_sleep(seconds):
        pytest.fail(f"mail was pending before the transport tried to sleep for {seconds} s")

    monkeypatch.setattr(loop_transport, "time",
                        SimpleNamespace(time=time.time, monotonic=time.monotonic, sleep=unexpected_sleep))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", observe_wait)

    def fake_call(_llm, messages, _model, _tools, _effort, _max_retries, _drive_logs,
                  _task_id, _round_idx, _event_queue, accumulated_usage, *_a, **_k):
        seen.append(json.dumps(messages))
        if len(seen) == 1:
            write_owner_message(tmp_path, "also check the brakes", "t-wait")
            accumulated_usage["_last_llm_error_kind"] = "transport_unavailable"
            return None, 0.0
        accumulated_usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "done"}, 0.0

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.is_direct_chat = True
    result, usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert result == "done"
    assert usage.get("reason_code") is None
    assert waits == [(loop_transport.NETWORK_WAIT_BACKOFF_START_SEC, True)]
    assert any(pending)
    assert len(seen) == 2
    assert "also check the brakes" not in seen[0]
    assert "also check the brakes" in seen[1]


@pytest.mark.parametrize("facts", [{}, {"is_direct_chat": True}], ids=["queued", "chat"])
@pytest.mark.parametrize("closure", ["recovered", "error_kind_changed"])
def test_episode_owner_texts(tmp_path, monkeypatch, closure, facts):
    """Every wait promises that Stop cancels it and says when it resumes; a redial that got past the connect phase and
    failed otherwise closes with its durable row alone, and the ordinary failure policy speaks next."""
    clock = _FakeClock(monkeypatch)
    ctx = _ctx(**facts)
    notes = _NoteRecorder()
    episode = _enter(tmp_path, ctx, notes, task_id="t-texts")
    clock.now += 90.0
    outcome = {
        "recovered": dict(msg_present=True, error_kind=""),
        "error_kind_changed": dict(msg_present=False, error_kind="provider_transient"),
    }[closure]
    assert loop_transport.reconcile_transport_wait(
        episode, ctx, drive_logs=tmp_path, task_id="t-texts", model="m", emit_progress=notes, **outcome,
    ) is None

    assert notes.texts == [ENTRY] + ([RECOVERY] if closure == "recovered" else [])
    assert notes.incidents == [None] * len(notes.texts)
    last = _read_network_wait_events(tmp_path)[-1]
    assert (last["phase"], last.get("detail")) == {
        "recovered": ("recovered", None),
        "error_kind_changed": ("ended", "error_kind_changed:provider_transient"),
    }[closure]


def test_agent_progress_seam_projects_an_explicit_incident():
    """Explicit incidents retain their typed projection; ordinary notes stay plain."""
    from ouroboros.agent import OuroborosAgent

    events = queue.Queue()
    agent = SimpleNamespace(
        _last_progress_ts=None, _event_queue=events, _current_chat_id=7,
        _current_task_id="eph1",
        tools=SimpleNamespace(_ctx=SimpleNamespace(is_direct_chat=True)),
        _subagent_progress_meta=lambda _event: {},
    )
    OuroborosAgent._emit_progress(
        agent, "waiting",
        incident={"task_incident": "network_wait", "toast_once": "eph1:network_wait:entered:1"},
    )
    event = events.get_nowait()
    assert event["is_progress"] is True
    assert event["task_id"] == "eph1"
    assert event["progress_meta"] == {
        "task_incident": "network_wait",
        "toast_once": "eph1:network_wait:entered:1",
        # A transport-wait note is the host talking about the turn, so the card
        # shows the row and keeps its title; the toast pair is unaffected.
        "narration": False,
    }
    OuroborosAgent._emit_progress(agent, "plain note")
    assert "task_incident" not in events.get_nowait().get("progress_meta", {})


@pytest.mark.parametrize("exceptions, local, named", [
    ("", False, " through the proxy proxy.example:8080 set on this computer"), ("openrouter.ai", False, ""), ("", True, "")],
    ids=["through", "excepted", "built-in"])
def test_a_wait_names_the_proxy_a_request_did_not_get_through(tmp_path, monkeypatch, exceptions, local, named):
    """A proxy in the computer's settings that does not carry the provider: chats waited without end, and nothing on the
    screen named it, nor did the later note, the only one a messenger hears. Its host and port are said, never the name
    and password in its address; and nothing for the built-in model, which no proxy carries."""
    from tests._proxies import behind_a_proxy

    clock = _FakeClock(monkeypatch)
    behind_a_proxy(monkeypatch, "http://anna:se/cret@proxy.example:8080", exceptions=exceptions, system=True)
    ctx, notes = _ctx(active_use_local=local), _NoteRecorder()
    _enter(tmp_path, ctx, notes)
    episode = loop_transport.TransportWaitEpisode.resumed(
        {"wait_cause": "transport_unavailable", "waited_sec": 60.0}, clock.now, time.time())
    assert _step(episode, tmp_path, SimpleNamespace(_ctx=ctx), notes) is True
    first, later = notes.texts
    assert first == ENTRY.replace(" — ", f"{named} — ", 1)
    assert later.startswith(f"🌐 Still waiting for a provider connection{named} — ")
