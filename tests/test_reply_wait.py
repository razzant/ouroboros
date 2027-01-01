"""What the chat a reply was asked for in hears while that reply waits for its model (``ouroboros/reply_wait.py``): when,
in which words, by whose call, and through which bot. An outage's own notes are in ``tests/test_transport_wait_origin.py``.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import queue
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import (
    agent,
    chat_references,
    config,
    consciousness_view,
    dialogue_store,
    host_notice,
    i18n_memory,
    loop_transport,
    model_wait,
    project_dialogue,
    remote_engines,
    remote_ssh,
    reply_wait,
    route_health,
)
from ouroboros.gateways import claudexor as wire
from ouroboros.gateways import claudexor_metadata as metadata
from ouroboros.reply_wait import CONNECTION, Waits
from ouroboros.store import StoreBusy
from ouroboros.task_results import write_task_result
from tests._execution_clock_seams import _Started, capture_start
from tests.test_model_wait_live_wakes import _quota_error, _StubLLM, _waiter

NOW = datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc).timestamp()
PRIVATE = {"kind": "telegram", "conversation_id": "42", "bot_id": "123", "host_address": "root"}
GROUP = {**PRIVATE, "conversation_id": "-10042"}
QUESTION = {"chat_id": 42, "client_message_id": "tg:123:42:51"}
OFF = {"auto_continue": False, "requires_owner_action": True}
SIGN_IN = {"reason": "auth", "access_reason": "auth", "requires_owner_action": True}
RETRIES = "Ouroboros keeps trying by itself."
TRY_AGAIN = "Once access is back, press Try again on this work's card in the app; other choices are there too."
RESIGN = "Sign in again from this work's card in the app; the reply then continues by itself."
BACK = "The model answers again. The reply continues."


def _at(seconds):
    return datetime.fromtimestamp(NOW + seconds, timezone.utc).isoformat()


def _row(**facts):
    """One call's wait as ``TaskModelWait.wait`` publishes it: a Codex account without quota, going on by itself."""
    return {"wait_id": "main", "source": "codex", "model": "claudexor::codex=gpt-6.2-astra", "reason": "quota",
            "access_reason": "quota", "credential_profile_id": "work", "reset_at": "", "auto_continue": True,
            "requires_owner_action": False, **facts}


@pytest.fixture
def clock(tmp_path, monkeypatch):
    """The hour a wait is told by, moved by hand: 25 December 2026, 12:00 where the install runs. ``root`` keeps the record
    of the work."""
    now = SimpleNamespace(passed=0.0, root=tmp_path)
    now.time, now.monotonic = lambda: NOW + now.passed, lambda: 1_000.0 + now.passed
    for module in (reply_wait, consciousness_view):
        monkeypatch.setattr(module, "time", now)
    monkeypatch.setattr(consciousness_view, "_DISPLAY_ZONE", timezone(timedelta(hours=3)))
    write_task_result(tmp_path, "work", "running")
    return now


def _phone():
    """What a chat was told, ``(mark, the line a phone shows)``, and the typed progress path that tells it."""
    said = []

    def tell(text, *, incident):
        said.append((incident["transport"]["reply_wait"], host_notice.view({"text": text, "role": "system", **incident})["notice"]["line"]))

    return said, tell


def _work(clock, chat=PRIVATE, *, saved=None, **task):
    """One execution of a work that ``chat`` asked for, opened as its agent opens it from the checkpoint ``saved``, if there
    is one, and what it told there."""
    task = {"id": "work", "origin_message_ref": QUESTION, **task}
    owner = model_wait.TaskModelWait(task=task, drive_root=clock.root, event_queue=None, worker_slot_held=False)
    if saved is not None:
        agent._restore_saved_clocks(SimpleNamespace(task_id=task["id"], model_wait_context=owner, task_started_at=None), task,
                                    {"model_wait": json.loads(json.dumps(saved))})
    said, owner.reply_wait.emit_progress = _phone()
    owner.reply_wait.chat = chat
    return owner.reply_wait, said


def _mark(facts):
    return facts and facts["transport"]["reply_wait"]


def _answer(wait, **facts):
    """A round's accepted answer, its note said as the loop says it (``loop_transport.reconcile_transport_wait``)."""
    words, mark = wait.answered(**{"outage": False, "lost": False, **facts})
    if words:
        reply_wait.say(wait.emit_progress, words, mark)


@pytest.mark.parametrize("facts, at_once", [
    (SIGN_IN, True), (OFF, True), ({"reset_at": _at(7200)}, True),
    ({"reset_at": _at(30)}, False), ({}, False),  # over soon, or nobody knows when
], ids=["sign-in", "auto-continue off", "a reset in two hours", "a reset in half a minute", "an unknown reset"])
def test_a_wait_is_told_at_once_when_the_owner_can_act_or_it_is_long_and_else_once_it_lasts(clock, facts, at_once):
    wait, said = _work(clock)
    for second in range(0, 240, 2):
        clock.passed = second
        wait.on_access(_row(**facts), checked=True)
        assert len(said) == (1 if at_once or second >= 60 else 0), second


def test_access_that_only_seems_back_counts_from_its_first_refusal(clock):
    """The catalogue offers the account again at every look and the call it lets go is refused again: no wait is ever
    long, and none sleeps, yet the reply has been waiting all along."""
    wait, said = _work(clock)
    for second in range(0, 120, 4):
        clock.passed = second
        wait.on_access(_row(wait_id=f"call-{second}", **SIGN_IN), checked=False)
        wait.left(f"call-{second}")
        assert len(said) == (second >= 60), second


def test_the_chat_hears_again_only_what_changes_for_its_reader(clock):
    wait, said = _work(clock)
    heard = []
    for passed, facts, news in [
        (0, {"reset_at": _at(7200)}, "The reset is expected at 14:00 (UTC+03:00). " + RETRIES),
        (10, {"reset_at": _at(7440)}, ""),  # the engine's forecast wanders by minutes
        (20, {"reset_at": _at(3600)}, ""),  # sooner is no loss to its reader
        (30, {"reset_at": _at(10800)}, ""), (90, {"reset_at": _at(10800)}, "The reset is expected at 15:00 (UTC+03:00). " + RETRIES),
        (100, {"reset_at": _at(10800), **OFF}, "The reset is expected at 15:00 (UTC+03:00). " + TRY_AGAIN),
        (110, {"reset_at": _at(10800)}, "The reset is expected at 15:00 (UTC+03:00). " + RETRIES),
        (10900, {"reset_at": _at(10800)}, ""),  # just past its time
        (11110, {"reset_at": _at(10800)}, ""), (11170, {"reset_at": _at(10800)}, "The expected reset time has passed. " + RETRIES),
        (11180, {"reset_at": _at(97200)}, ""), (11240, {"reset_at": _at(97200)}, "The reset is expected at Dec 26 15:00 (UTC+03:00). " + RETRIES),
    ]:
        clock.passed = passed
        wait.on_access(_row(**facts), checked=True)
        heard += [f"The reply is waiting: Codex has no quota left. {news}"] if news else []
        assert [line for _mark, line in said] == heard, passed
    assert [mark for mark, _line in said] == ["entered", "entered", "action_required", "entered", "entered", "entered"]


POOL = {"reset_at": _at(36000)}  # one forecast and one step for every cause a pool can name


@pytest.mark.parametrize("first, second, words", [
    (SIGN_IN, {**SIGN_IN, "credential_profile_id": "home"}, "the Codex account home needs a new sign-in"),
    (SIGN_IN, POOL, "Codex has no quota left"),
    (POOL, {**POOL, "access_reason": "auth_quota"}, "some Codex accounts need a new sign-in, the others have no quota left"),
    ({**POOL, "access_reason": "auth_quota"}, {**POOL, "access_reason": "unavailable"}, "no Codex account can take it now"),
], ids=["two accounts", "sign-in, quota", "quota, mixed", "mixed, unavailable"])
def test_a_pool_that_turns_from_one_refusal_to_another_tells_only_the_one_that_lasts(clock, first, second, words):
    wait, said = _work(clock)
    for turn in range(60):  # by turns for two minutes, then the second alone from its look at 116 seconds
        clock.passed = turn * 4
        wait.on_access(_row(**(first if turn < 30 and turn % 2 == 0 else second)), checked=True)
        assert len(said) == 1 + (clock.passed >= 176), clock.passed
    assert f"The reply is waiting: {words}." in said[1][1]


def test_the_same_account_name_at_another_service_is_another_sign_in(clock):
    wait, said = _work(clock)
    for source in ("codex", "claude"):
        for _look in range(2):
            wait.on_access(_row(source=source, **SIGN_IN), checked=True)
    assert said == [("action_required", f"The reply is waiting: the {service} account work needs a new sign-in. {RESIGN}")
                    for service in ("Codex", "Claude")]


def test_a_wait_of_another_kind_counts_from_its_own_start(clock):
    """The minute an outage has been told of is not the next refusal's, nor a quota's, told or not, the next outage's."""
    wait, said = _work(clock)
    wait.on_access(_row(), checked=True)  # refused once and let go: nobody was told
    wait.left("main")
    clock.passed = 65
    assert wait.on_connection(5.0, 4.0, confirm=False) is None  # this outage is five seconds old
    clock.passed = 120
    assert _mark(wait.on_connection(60.0, 4.0, confirm=False)) == "entered"
    for second in range(130, 210, 2):
        clock.passed = second
        wait.on_access(_row(), checked=True)
        assert len(said) == (second >= 190), second
    wait.left("main")
    clock.passed = 220
    assert wait.on_connection(10.0, 4.0, confirm=False) is None
    clock.passed = 270
    assert _mark(wait.on_connection(60.0, 4.0, confirm=False)) == "entered"


def test_of_the_calls_that_wait_at_once_one_speaks_and_only_an_answer_to_all_ends_the_wait(clock):
    wait, said = _work(clock)
    quota, lost = _row(reset_at=_at(36000)), _row(wait_id="light", source="claude", **SIGN_IN)
    for turn in range(10):
        clock.passed = turn * 30
        wait.on_access(quota, checked=True)
        wait.on_access(lost, checked=True)
        assert wait.on_connection(300.0, 60.0, confirm=False) is None  # the step the owner can take keeps the word
    assert [mark for mark, _line in said] == ["entered", "action_required"]
    wait.left("light")
    _answer(wait)
    assert len(said) == 2  # one call was answered; the other still waits
    wait.on_access(quota, checked=True)
    wait.left("main")
    for _round in range(2):
        _answer(wait)
    assert [mark for mark, _line in said] == ["entered", "action_required", "entered", "recovered"]
    assert said[-1] == ("recovered", BACK)


@pytest.mark.parametrize("facts, chat, line", [
    ({"reset_at": _at(10800)}, PRIVATE, "The reply is waiting: Codex has no quota left. The reset is expected at 15:00 (UTC+03:00). " + RETRIES),
    (OFF, PRIVATE, "The reply is waiting: Codex has no quota left. The reset time is not known. " + TRY_AGAIN),
    (SIGN_IN, PRIVATE, "The reply is waiting: the Codex account work needs a new sign-in. " + RESIGN),
    ({**SIGN_IN, **OFF}, PRIVATE, "The reply is waiting: the Codex account work needs a new sign-in. "
                                  "Sign in again from this work's card in the app, then press Try again there."),
    (SIGN_IN, GROUP, "The reply is waiting: Codex needs a new sign-in. " + RESIGN),  # others read it there
    ({**SIGN_IN, "credential_profile_id": ""}, PRIVATE, "The reply is waiting: Codex needs a new sign-in. " + RESIGN),
    ({"access_reason": "auth_quota", "reset_at": _at(10800)}, PRIVATE,
     "The reply is waiting: some Codex accounts need a new sign-in, the others have no quota left. "
     "The reset is expected at 15:00 (UTC+03:00). " + RETRIES),
    ({"access_reason": "unavailable", "reset_at": _at(10800)}, PRIVATE,
     "The reply is waiting: no Codex account can take it now. The reset is expected at 15:00 (UTC+03:00). " + RETRIES),
    ({**SIGN_IN, "access_reason": ""}, PRIVATE, "The reply is waiting for access to Codex. " + TRY_AGAIN),  # an unconfirmed cause
    *(({"reset_at": reset}, PRIVATE, "The reply is waiting: Codex has no quota left. The reset time is not known. " + RETRIES)
      for reset in ("soon", "9999-12-31T23:00:00+00:00")),  # no date, and one past the last day a clock here can show
], ids=["quota", "auto off", "sign-in", "sign-in, auto off", "in a group", "no known account", "mixed pool", "dated pool",
        "unconfirmed", "a malformed reset", "a reset out of range"])
def test_the_line_names_the_cause_the_time_and_the_step(clock, facts, chat, line):
    """The words of DESIGN §5 "Subscription waits inside task cards": a mixed pool names both causes, a dated pool claims no
    quota. The one account that needs a sign-in is named as on the card, in the owner's private chat alone."""
    wait, said = _work(clock, chat)
    for clock.passed in (0, 60):
        wait.on_access(_row(refusal_words="Top up at https://provider.example", **facts), checked=True)
    assert [text for _mark, text in said] == [line]


@pytest.mark.parametrize("facts, line", [
    ({"reason": "connection_unavailable"}, "The reply is waiting: the connection to OpenAI is turned off or removed. "
     "Restore the existing access, for example by re-enabling the connection. " + RETRIES),
    ({"reason": "auth"}, "The reply is waiting for access to OpenAI. " + TRY_AGAIN),  # a key, never a sign-in
])
def test_a_direct_connection_is_named_by_its_own_name(clock, facts, line):
    row = {**_row(model="openai::gpt-6.1-terra", source="", connection="openai", credential_profile_id="", **OFF), **facts}
    del row["access_reason"]  # only a subscription's refusal has a confirmed cause of its own
    wait, said = _work(clock)
    wait.on_access(row, checked=True)
    assert said == [("action_required", line)]


@pytest.mark.parametrize("told, outage, lost, words", [
    (None, True, False, None), (None, False, True, None),
    (Waits(CONNECTION), True, False, ""), (Waits(CONNECTION), False, False, BACK),  # its episode closed before another call answered
    (Waits("codex"), True, False, BACK), (Waits("codex"), True, True, ""),
])
def test_an_answer_ends_what_was_told_once(clock, told, outage, lost, words):
    """Without words of its own (``""``) the end is said by the closing note of the outage or of the lost answers."""
    wait, _said = _work(clock)
    wait.told = told
    said, facts = wait.answered(outage=outage, lost=lost)
    assert (said, _mark(facts)) == (("", None) if words is None else (words, "recovered"))
    assert wait.answered(outage=outage, lost=lost) == ("", None)


def test_a_work_that_owes_no_messenger_a_line_asks_the_store_nothing(clock, monkeypatch):
    """What the app was told is remembered in memory alone, and a fresh work that never waited does not look who asked."""
    for name in ("handoff_row", "patch_handoff"):
        monkeypatch.setattr(reply_wait, name, lambda *_args: pytest.fail("the store was asked"))
    wait, said = _work(clock, {})
    wait.on_access(_row(**SIGN_IN), checked=True)
    wait.left("main")
    assert [wait.on_connection(60.0, 60.0, confirm=False) for _look in range(2)] == [{}, None]
    assert [wait.answered(outage=True, lost=False) for _round in range(2)] == [("", {}), ("", None)] and said == []
    fresh, _said = _work(clock)
    del fresh.chat
    assert fresh.answered(outage=True, lost=False) == ("", None) and "chat" not in vars(fresh)


@pytest.mark.parametrize("ends", [False, True], ids=["that it waits", "that the model answers"])
def test_a_line_the_works_own_queue_refuses_told_nobody_and_is_offered_again(clock, monkeypatch, ends):
    """An explicit ``False`` of the typed path says that nothing was enqueued. What was told stands as before, for a copy of
    the work that goes on from here too. The wait is offered anew each minute, its end twice at each answer: there may be no
    other."""
    wait, said = _work(clock)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait.owner)
    tell, tried, before = wait.emit_progress, [], None
    if ends:
        wait.on_access(_row(**SIGN_IN), checked=True)
        wait.left("main")
        before = wait.told

    def full(text, *, incident):
        tried.append(clock.passed)
        return False if clock.passed < 200 else tell(text, incident=incident)

    wait.emit_progress = full
    for clock.passed in range(0, 400, 20):
        _answer(wait) if ends else wait.on_access(_row(**SIGN_IN), checked=True)
        if clock.passed < 200:
            row = reply_wait.handoff_row(clock.root, "work", wait._op_id())
            assert row["told"] == (list(before) if before else None) and wait.told == before
    assert tried == ([*sorted([*range(0, 200, 20)] * 2), 200] if ends else [0, 60, 120, 180, 240])
    assert [mark for mark, _line in said] == ["action_required", "recovered"][:1 + ends]


@pytest.mark.parametrize("over", ["an outage", "an access"])
def test_a_refused_change_of_cause_is_offered_again_a_minute_later(clock, monkeypatch, over):
    """With a look each minute: the new cause is met at 60 seconds, has lasted at 120 and is refused then by the queue."""
    wait, _said = _work(clock)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait.owner)
    tried = []
    wait.emit_progress = lambda _text, **_facts: tried.append(clock.passed) or clock.passed != 120
    for clock.passed in range(0, 360, 60):
        if over == "an access":
            wait.on_access(_row(reset_at=_at(36000), **({"access_reason": "auth_quota"} if clock.passed else {})), checked=True)
        elif facts := wait.on_connection(60.0, 60.0, "the primary provider" if clock.passed else "a connection", confirm=False):
            reply_wait.say(wait.emit_progress, "Still waiting", facts)
    assert sorted(set(tried)) == [0, 120, 180]


@pytest.mark.parametrize("fails", ["who asked", "what was told", "what is told now", "the queue", "after it went out"])
def test_the_end_of_a_wait_told_on_the_only_round_left_survives_one_refusal(clock, monkeypatch, fails):
    """No later answer would say it. Tried once more only while nothing can have gone out."""
    earlier, _said = _work(clock)
    untold = earlier.owner.continuation_state()
    earlier.on_access(_row(**SIGN_IN), checked=True)
    wait, said = _work(clock, saved=untold, _attempt=2, _working_recovery={})
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait.owner)
    tell, failures = wait.emit_progress, [StoreBusy("another writer holds it")]

    def once(real, *args, **kwargs):
        if failures:
            raise failures.pop()
        return real(*args, **kwargs)

    def note(text, *, incident):
        if fails == "the queue" and failures:
            return bool(failures.clear())
        tell(text, incident=incident)
        if fails == "after it went out":
            raise RuntimeError("the line went out; what followed it did not")

    if fails == "who asked":
        del wait.chat
        monkeypatch.setattr(chat_references, "reply_transport_from_metadata", functools.partial(once, lambda *_a, **_kw: PRIVATE))
    elif fails in ("what was told", "what is told now"):
        name = "handoff_row" if fails == "what was told" else "patch_handoff"
        monkeypatch.setattr(reply_wait, name, functools.partial(once, getattr(reply_wait, name)))
    wait.emit_progress = note
    if fails == "after it went out":
        with pytest.raises(RuntimeError):
            _answer(wait)
    else:
        _answer(wait)
        assert not failures
    assert said == [("recovered", BACK)] and wait.told is None


@pytest.mark.parametrize("then", ["another state", "the last answer"])
def test_a_refused_line_holds_back_no_other(clock, monkeypatch, then):
    """The chat heard of the quota; the request to sign in was refused by the queue. Seconds later the work meets another
    state or is answered for good: neither waits for the minute after which that request is offered anew."""
    wait, said = _work(clock)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait.owner)
    wait.on_access(_row(reset_at=_at(7200)), checked=True)
    tell, wait.emit_progress = wait.emit_progress, lambda _text, **_facts: False
    clock.passed = 10
    wait.on_access(_row(**SIGN_IN), checked=True)
    wait.emit_progress, clock.passed = tell, 15
    if then == "another state":
        wait.on_access(_row(reset_at=_at(7200), **OFF), checked=True)
    wait.left("main")
    _answer(wait)
    assert [mark for mark, _line in said] == ["entered", *["action_required"] * (then == "another state"), "recovered"]


def test_an_apps_refused_note_is_no_line_of_a_messenger(clock, monkeypatch):
    wait, _said = _work(clock, {})
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait.owner)
    monkeypatch.setattr(wait, "refused", lambda: pytest.fail("no chat was to hear it"))
    reply_wait.say(lambda _text, **_facts: False, "Still waiting", wait.on_connection(60.0, 60.0, confirm=False))


PROVIDER, PRIMARY, WINDOW = "a provider connection", "the primary provider", "the provider Retry-After window"


@pytest.mark.parametrize("met, told_at", [
    ([PROVIDER, *[PRIMARY] * 4], [60, 180]),  # it lasts: said once the chat's own has been wrong for a minute
    ([PROVIDER, PRIMARY] * 6, [60]), ([PROVIDER, PRIMARY, reply_wait.ENGINE] * 4, [60]),  # by turns, at every try
    ([*[PROVIDER] * 3, *[reply_wait.ENGINE] * 3, *[PROVIDER] * 3], [60, 300, 480]),
], ids=["another cause", "two by turns", "three by turns", "there and back"])
def test_an_outage_that_changes_its_cause_says_so_once_the_new_one_lasts(clock, met, told_at):
    wait, _said = _work(clock)
    heard = []
    for lap, cause in enumerate(met, 1):  # a try each minute, however long the whole outage has lasted
        clock.passed = 60 * lap
        if cause != reply_wait.ENGINE:
            wait.engine_answers()  # a redial that its provider fails has reached its engine
        if wait.on_connection(clock.passed, 60.0, cause, confirm=False):
            heard.append(clock.passed)
            assert wait.told == Waits(CONNECTION, cause)
    assert heard == told_at


def test_a_provider_that_asks_to_wait_long_is_told_at_once_in_an_outage_already_told(clock):
    wait, _said = _work(clock)
    looks = [(PROVIDER, 60.0), (WINDOW, 1800.0), (WINDOW, 300.0), (PROVIDER, 60.0), (WINDOW, 1800.0)]
    assert [_mark(wait.on_connection(60.0, pause, cause, confirm=False)) for cause, pause in looks] == [
        "entered", "entered", None, None, None]
    assert _mark(wait.on_connection(60.0, 60.0, WINDOW, confirm=True)) == "action_required"  # the owner's own step


@pytest.fixture
def engine_lost(clock, monkeypatch):
    """One send of an awaited reply whose Claudexor engine stays silent for ``silent`` seconds, before it was given the
    request or after: ``_ModelInvocation``'s own waits, on the clock moved by hand. ``silent`` as spans of time: the send
    then lives through each, answered between them. ``unread``: the operation is ready at once and its state is read each
    time; that read of its answer fails for ``silent`` seconds. ``clock.heard``: when its chat was told."""
    from ouroboros import llm_claudexor, model_concurrency
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.usage_accounting import UsageScope, usage_scope

    clock.sleep = lambda seconds: setattr(clock, "passed", clock.passed + seconds)
    for module in (llm_claudexor, model_concurrency, loop_transport):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 1.0)

    def run(*, sent, silent, chat=PRIVATE, seat="", reach=None, server="", unread=None, before=None, proof=None):
        spans = silent if isinstance(silent, list) else [(0.0, silent)]

        class Gateway:
            def operations(self, **_kw):
                return []

            def create_model_operation(self, *_args, **_kw):
                pytest.fail("the engine has this operation: no second one is created")

            def get_model_operation(self, operation, **_kw):
                assert operation == "op"
                if not unread and any(start <= clock.passed < end for start, end in spans):
                    raise ClaudexorUnavailable("daemon_unreachable", "offline")
                if not unread and clock.passed < spans[-1][0]:
                    return {"id": operation, "state": "running"}
                return {"id": operation, "state": "succeeded", "dispatch": {"state": "response_received"},
                        "response": {"state": "ready", "ref": {"sha256": "exact"}}}

            def get_model_result(self, operation, *, timeout_sec, **_kw):
                assert operation == "op"
                if unread and clock.passed < spans[-1][1]:
                    unread(timeout_sec)
                return b'{"outcome":"completed","message":{"content":"the same answer"}}'

            def close(self):
                pass

        def started(**_kw):
            if clock.passed < spans[0][1]:
                raise ClaudexorUnavailable("daemon_not_answering", "offline")
            return Gateway()

        call = llm_claudexor._ModelInvocation({"usage_model": "claudexor::codex=test", "connection": server}, {},
                                              {"timeout": spans[-1][1]})
        for step in ("retain", "admit_role", "bind_engine_identity"):
            monkeypatch.setattr(call, step, lambda *_args: None)
        monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", reach or started)
        monkeypatch.setattr(llm_claudexor, "read_owned_gateway", lambda *, timeout_sec=None: Gateway())
        task = {"id": "work", "origin_message_ref": QUESTION, "metadata": {"origin_message_ref": QUESTION}}
        scope = UsageScope(drive_root=clock.root, task_id="work", root_task_id="work", review_slot_id=seat)
        with usage_scope(scope), model_wait.task_model_wait_scope(
                task=task, drive_root=clock.root, event_queue=None, worker_slot_held=False) as owner:
            owner.tool_context = SimpleNamespace(task_id="work")
            (said, tell), clock.heard = _phone(), []
            owner.reply_wait.emit_progress = lambda text, **facts: (clock.heard.append(clock.passed), tell(text, **facts))[1]
            owner.reply_wait.chat = chat
            if before:
                before(owner.reply_wait)
            if proof:
                monkeypatch.setattr(llm_claudexor, "require_model_inputs", lambda *_args: proof() or {})
            if not sent and silent is spans:
                call.open(SimpleNamespace(attempt_id="attempt", drive_root=clock.root))
            if sent or silent is spans:
                call.operation_id, call.invocation_id, call.task_id, call.root = "op", "attempt", "work", clock.root
                call.create_attempted, call.gateway = True, Gateway()
                from tests._native_model_testing import round_attempts

                if seat:  # This critic has its own timeout and never owns the chat's wait.
                    with pytest.raises(llm_claudexor.ClaudexorModelError) as stopped:
                        call.receive()
                    assert stopped.value.same_operation_recoverable and clock.passed == call.timeout
                else:
                    with round_attempts(clock.root):
                        assert call.receive()["message"]["content"] == "the same answer"
            else:
                with pytest.raises(llm_claudexor.ClaudexorModelNotDispatched):
                    call.open(SimpleNamespace(attempt_id="attempt", drive_root=clock.root))
            # The loop reports recovery inside the scope. Preserve that live binding
            # for the test's next step before the fixture closes the wait.
            return copy.copy(owner.reply_wait), said

    return run


@pytest.mark.parametrize("sent, line", [
    (False, "The reply is waiting for the Claudexor engine. This request was not sent ($0). " + RETRIES),
    (True, "The reply is waiting for the Claudexor engine. It may already have the request, so no second one is started. "
           + RETRIES),
], ids=["before the request was sent", "after the engine took it"])
def test_an_engine_that_stays_silent_within_one_call_is_told_after_a_minute_and_once(clock, engine_lost, sent, line):
    """No note of an outage is written before the call ends, and that can take it hours."""
    wait, said = engine_lost(sent=sent, silent=600.0)
    assert said == [("entered", line)]
    if not sent:  # the outage's own notes go on from what the chat knows
        assert wait.on_connection(660.0, 60.0, reply_wait.ENGINE, confirm=False) is None
    _answer(wait)
    assert said[1:] == [("recovered", BACK)]


def test_a_catalog_silent_twice_in_an_outage_already_told_is_the_engine_s_own_silence(clock, engine_lost):
    """The chat was told of the provider; now the engine answers its handshake each time and not what proves the file."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    reads = [60.0, 60.0, 0.0]

    def proof():
        if waited := reads.pop(0):
            clock.passed += waited
            raise ClaudexorUnavailable("daemon_not_answering", "the read timed out")

    def provider(wait):
        clock.passed = 60.0
        assert wait.on_connection(60.0, 60.0, PROVIDER, confirm=False)

    wait, said = engine_lost(sent=False, silent=[(0.0, 0.0), (400.0, 400.0)], before=provider, proof=proof)
    assert [mark for mark, _line in said] == ["entered"] and "waiting for the Claudexor engine" in said[0][1]
    assert not reads and wait.told == Waits(CONNECTION, reply_wait.ENGINE)


@pytest.mark.parametrize("read", ["fails at once", "hangs", "does not match its hash"])
def test_an_answer_that_is_ready_and_cannot_be_read_is_told_after_a_minute_and_once(clock, engine_lost, read):
    """The engine tells the operation's state each time, and that is no answer: the reply still waits for it."""
    def unread(timeout_sec):
        if read == "hangs":
            clock.sleep(timeout_sec)
        if read == "does not match its hash":
            raise wire.ClaudexorUnavailable("model_payload_integrity_error", "not the bytes it named")
        raise wire.ClaudexorUnavailable("daemon_unreachable", "no answer", observation_timeout=True)

    wait, said = engine_lost(sent=True, silent=300.0, unread=unread)
    assert [mark for mark, _line in said] == ["entered"] and 60.0 <= clock.heard[0] < 65.0
    _answer(wait)
    assert said[1:] == [("recovered", BACK)]


CUT_OFF = ", cut off after its headers"


@pytest.mark.parametrize("where", ["its catalogue", "a read of it by another call", "a server's handshake", "a renewed forward",
                                   "its catalogue" + CUT_OFF, "a server's handshake" + CUT_OFF])
def test_an_engine_that_accepts_the_connection_and_says_nothing_is_no_silence_for_the_chat(
        clock, engine_lost, monkeypatch, tmp_path, where):
    """One read may not take the send's whole time: the chat hears after a minute, whoever holds the read, and the send
    goes on asking until its own time is over, not a second longer. Of a server, reaching it is such a read too."""
    descriptor, bounds = tmp_path / "control-api.json", []
    descriptor.write_text("{}")
    endpoint = wire.DaemonEndpoint("127.0.0.1", 9999, "t", str(descriptor), metadata.descriptor_stamp(descriptor))

    def hang(seconds):
        bounds.append(seconds)
        clock.sleep(seconds)

    def silence(request):
        hang(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("not a byte", request=request)
        yield  # a body, when its headers came

    def answer(request):
        if where == "a renewed forward":
            raise httpx.ConnectError("nothing listens there", request=request)
        return httpx.Response(200, content=silence(request)) if where.endswith(CUT_OFF) else next(silence(request))

    class Joined(Future):
        def result(self, timeout=None):
            hang(timeout)
            return super().result(timeout=0)  # its own TimeoutError: before Python 3.11 not the built-in one

    if where == "a read of it by another call":
        metadata._select(metadata.endpoint_generation(endpoint))[2] = Joined()
    client = httpx.Client
    monkeypatch.setattr(wire.httpx, "Client", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(remote_ssh, "time", clock)
    monkeypatch.setattr(remote_ssh, "renew_forward", lambda _row, facts, end, **_kw: hang(end - clock.monotonic()) or facts)
    monkeypatch.setattr(remote_engines, "engine_connection", lambda *_args, **_kw: {"remote_root": "/srv"})
    monkeypatch.setattr(remote_engines, "tunnel", lambda *_args, **_kw: {"connection": "vps"})
    monkeypatch.setattr(remote_engines, "RemoteEngineGateway", lambda _facts: wire.ClaudexorGateway(endpoint))

    server = "vps" if where.startswith(("a server's handshake", "a renewed forward")) else ""
    _wait, said = engine_lost(sent=False, silent=600.0, server=server, reach=lambda **_kw: wire.ClaudexorGateway(endpoint))
    assert ([mark for mark, _line in said], clock.heard) == (["entered"], [60.0])
    assert len(bounds) == 10 and max(bounds) == 60.0 and clock.passed == 600.0


@pytest.mark.parametrize("status, code, server", [(401, "auth_required", ""), (403, "forbidden", "vps"),
                                                  (503, "daemon_busy", "vps")])
@pytest.mark.parametrize("cut_off", [False, True])
def test_a_refusal_is_an_answer_even_when_its_body_never_comes(clock, engine_lost, monkeypatch, status, code, server, cut_off):
    """It ends the call at its first word; a server's engine that is busy says so itself (this computer's is waited for)."""
    def body(request):
        raise httpx.ReadTimeout("only its headers came", request=request)
        yield

    client = httpx.Client
    monkeypatch.setattr(wire.httpx, "Client", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(
        lambda request: httpx.Response(status, **{"content": body(request)} if cut_off else {"json": {"code": code}}))))
    gateway = wire.ClaudexorGateway(wire.DaemonEndpoint("127.0.0.1", 9999, "t"))
    monkeypatch.setattr(remote_engines, "gateway", lambda *_args, **_kw: gateway)
    _wait, said = engine_lost(sent=False, silent=600.0, server=server, reach=lambda **_kw: gateway)
    assert said == [] and clock.passed == 0.0


@pytest.mark.parametrize("sent, silent, heard", [
    (True, [(0.0, 50.0), (60.5, 110.0)], []), (False, [(0.0, 50.0), (50.5, 100.0)], []),
    (True, [(0.0, 100.0), (120.5, 300.0)], [60.0]),
], ids=["of one operation", "before it was sent and after", "the first of them told"])
def test_two_short_silences_of_an_engine_that_came_back_between_them_are_not_one_long(clock, engine_lost, sent, silent, heard):
    """Each counts from its own start. What the chat was told stands until the model itself answers."""
    wait, said = engine_lost(sent=sent, silent=silent)
    assert clock.heard == heard and bool(wait.told) is bool(heard)
    _answer(wait)
    assert [mark for mark, _line in said] == ["entered", "recovered"] * len(heard)


@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("facts", [{"silent": 50.0}, {"chat": {}}, {"chat": None}, {"seat": "critic"}],
                         ids=["back within a minute", "asked in the app", "no proven chat", "a reviewer's call"])
def test_a_silent_engine_is_told_only_to_the_chat_whose_reply_waits_for_it(engine_lost, sent, facts):
    wait, said = engine_lost(**{"sent": sent, "silent": 600.0, **facts})
    assert said == [] and wait.told is None  # so an app's own notes of the outage stay as they were


def test_a_line_that_may_have_gone_out_is_not_said_again(clock):
    wait, said = _work(clock)
    tell = wait.emit_progress

    def breaks_after(text, *, incident):
        tell(text, incident=incident)
        raise RuntimeError("the line went out; what followed it did not")

    wait.emit_progress = breaks_after
    for clock.passed in (0, 60, 600):
        wait.on_access(_row(**SIGN_IN), checked=True)
    assert [mark for mark, _line in said] == ["action_required"]


def test_the_agent_gives_its_works_wait_the_typed_progress_path(clock, monkeypatch):
    """``ToolContext.emit_progress_fn`` promises one argument and no answer; this path says that the line was not enqueued:
    the agent of this start has no queue."""
    captured = capture_start({"id": "work", "chat_id": 42}, clock.root, monkeypatch)
    assert captured.progress("A line", incident={"transport": PRIVATE}) is False
    assert captured.waiter.reply_wait.emit_progress is captured.waiter.tool_context is None


def test_a_resolved_executor_reaches_the_tools_and_the_wait_at_one_address(clock, monkeypatch):
    """A start binds its progress before its executor is known. The tools and the reply's wait both take the refreshed
    copy, and its address stays the work's own."""
    prepare, bound = agent.prepare_turn_step, []

    def prepared(owner, task, step, *args):
        try:
            return prepare(owner, task, step, *args)
        except _Started as started:  # the context is ready; the executor's facts come next
            bound.append(started)
            owner._current_task_metadata = {"delegation_role": "subagent", "parent_task_id": "parent"}
            task.update(effective_executor="blocked", executor_route="")
            return started.ctx, [], {"opening_effort": "low", "executor_blocked_route": "codex",
                                     "executor_blocked_reason": "quota"}

    def stop(*_args):
        raise _Started(bound[0].ctx)

    monkeypatch.setattr(agent, "prepare_turn_step", prepared)
    monkeypatch.setattr(agent, "_blocked_executor_terminal", stop)
    ready = capture_start({"id": "work", "chat_id": 42, "_attempt": 1}, clock.root, monkeypatch)
    before, after = bound[0].progress, ready.progress
    assert after is ready.ctx.emit_progress_fn and after is not before
    assert (after.task_id, after.chat_id, after.attempt) == (before.task_id, before.chat_id, before.attempt) == ("work", 42, 1)
    assert "executor_route" not in before.metadata
    assert (after.metadata["executor_route"], after.metadata["parent_task_id"]) == ("codex", "parent")


@pytest.fixture
def refused_call(tmp_path, monkeypatch, clock):
    """One call refused for its Codex quota in the real wait loop until its owner's Stop. ``looks``: what the card's Auto
    is switched to at each look, ``None`` for no switch. Returns its waiter and what the chat was told after ``told``."""
    from ouroboros.usage_accounting import UsageScope, usage_scope

    def run(looks, *, whose="the author's own", reset_at="", told=None):
        monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.001)
        monkeypatch.setattr(model_wait, "owner_awaits_current_call", lambda **_kw: whose != "nobody awaits it")
        monkeypatch.setattr(route_health, "announce_api_key_wait", lambda *_args: None)  # Main's own notice of it
        (said, tell), left = _phone(), iter(looks)
        waiter = _waiter(tmp_path)
        if whose != "outside the author's turn":  # the agent binds both at once
            waiter.reply_wait.emit_progress, waiter.tool_context = tell, SimpleNamespace(
                task_id="task-wait-1", root_task_id="task-wait-1", drive_root=tmp_path, budget_drive_root=tmp_path,
                emit_progress_fn=lambda _text: pytest.fail("a line of this wait has more to carry than its text"))
        waiter.reply_wait.chat, waiter.reply_wait.told = PRIVATE, told
        if whose == "a review operation's":
            waiter.row_facts = {"review_operation": {"operation_id": "op"}}
        error, model = _quota_error(), "claudexor::codex=gpt-6.1-terra"
        error.reset_at, error.physical_attempt_capture = reset_at, SimpleNamespace(state="settled")
        if whose == "refused for its API key":
            error, model = Exception("no money"), "openai/gpt-6.1-terra"
            error.task_resource_wait_reason = route_health.API_KEY_BILLING

        def control():
            if (auto := next(left, "Stop")) == "Stop":
                return "cancelled"
            for row in waiter.waits.values() if auto is not None else ():
                row["auto_continue"] = auto  # as an accepted switch is applied (``_drain_controls``)
                waiter._publish(row)

        waiter.owner_control = control
        scope = UsageScope(drive_root=tmp_path, task_id="task-wait-1", root_task_id="task-wait-1",
                           review_slot_id="seat" if whose == "a reviewer's" else "")
        with usage_scope(scope), pytest.raises(model_wait.ModelWaitInterrupted):
            waiter.wait(_StubLLM(), error, {"model": model, "model_role": "light", "use_local": False})
        return waiter, said

    return run


@pytest.mark.parametrize("whose", ["the author's own", "nobody awaits it", "a reviewer's", "a review operation's",
                                   "outside the author's turn", "refused for its API key"])
def test_only_the_authors_awaited_call_tells_the_chat_and_a_stop_claims_no_recovery(refused_call, whose):
    waiter, said = refused_call([None] * 4, whose=whose, reset_at=_at(7200))
    assert [mark for mark, _line in said] == (["entered"] if whose == "the author's own" else [])
    assert not waiter.reply_wait.open and bool(waiter.reply_wait.told) is bool(said)


def test_a_long_quota_behind_a_told_outage_is_told_at_the_first_look_with_its_day_and_zone(refused_call):
    _call, said = refused_call([None], told=Waits(CONNECTION), reset_at=_at(97200))
    assert said == [("entered", "The reply is waiting: Codex has no quota left. "
                                "The reset is expected at Dec 26 15:00 (UTC+03:00). " + RETRIES)]


@pytest.mark.parametrize("reset_at, when", [
    ("", "The reset time is not known."), (_at(7200), "The reset is expected at 14:00 (UTC+03:00)."),
], ids=["an unknown reset", "a known reset"])
def test_switching_auto_continue_on_the_card_changes_what_the_chat_is_asked_at_once(refused_call, reset_at, when):
    """Back on, its last line may not go on asking for Try again until the minute an unknown reset waits for is over."""
    _call, said = refused_call([None, False, None, True, None], reset_at=reset_at)
    quota = f"The reply is waiting: Codex has no quota left. {when} "
    assert said[-2:] == [("action_required", quota + TRY_AGAIN), ("entered", quota + RETRIES)]
    assert said[:-2] == ([("entered", quota + RETRIES)] if reset_at else [])


@pytest.mark.parametrize("waits_again", [True, False])
@pytest.mark.parametrize("goes_on", [
    {"_budget_pause_resume": {"paused_duration_sec": 5.0}}, {"_attempt": 2, "_working_recovery": {}},
    {"id": "again", "timeout_retry_from": "work"},
], ids=["after a Pause", "after its process was lost", "as a new work for the same question"])
def test_a_work_that_goes_on_from_an_older_checkpoint_knows_what_its_chat_has_heard(clock, goes_on, waits_again):
    """A checkpoint is saved between two rounds, a wait is told and ends within one. So neither that the chat was told nor that
    it heard the end is in there: it hears no second request to sign in, one end, and no end of a wait that ended before."""
    write_task_result(clock.root, "again", "running")
    first, said = _work(clock)
    untold = first.owner.continuation_state()
    first.on_access(_row(**SIGN_IN), checked=True)
    told = first.owner.continuation_state()
    second, heard = _work(clock, saved=untold, **goes_on)
    if waits_again:
        second.on_access(_row(**SIGN_IN), checked=True)
        second.left("main")
    assert len(said) == 1 and heard == []
    for _round in range(2):
        _answer(second)
    assert heard == [("recovered", BACK)]
    third, silent = _work(clock, saved=told, **goes_on)
    _answer(third)
    assert silent == []


def test_an_execution_that_another_replaced_tells_the_chat_nothing_more(clock):
    first, said = _work(clock)
    first.on_access(_row(**SIGN_IN), checked=True)
    second, heard = _work(clock, _attempt=2, _working_recovery={})
    _answer(second)
    first.on_access(_row(source="claude", **SIGN_IN), checked=True)
    first.left("main")
    _answer(first)
    assert (len(said), heard) == (1, [("recovered", BACK)])


def test_an_outage_saved_by_an_older_version_still_owes_its_end(tmp_path):
    with model_wait.task_model_wait_scope(task={"id": "older"}, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as older:
        loop_transport.TransportWaitEpisode.resumed(
            {"started_monotonic": 0.0, "waited_sec": 90.0, "reply_wait_told": True}, 20.0, 20.0)
        assert older.reply_wait.told == Waits(CONNECTION)


@pytest.fixture
def phone(tmp_path, monkeypatch, clock):
    """One work asked for in the owner's Telegram chat 42 (or in the app), its lines carried by the host's real delivery
    and the bundled bridge to the Bot API stub. ``chat.shown()``: ``(text as its client sends it, with sound)`` as that chat
    stands now."""
    from ouroboros.agent import OuroborosAgent
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.utils import append_jsonl
    from supervisor import events_chat_delivery as delivery
    from supervisor import message_bus
    from tests.test_telegram_subagent_cards import _Rec, _setup

    def open_chat(*, asked="tg:123:42:51", token="123:token", **settings):
        plugin, api = _setup(tmp_path, monkeypatch, **settings)
        api.get_settings = lambda _keys: {"TELEGRAM_BOT_TOKEN": token}
        monkeypatch.setattr(_Rec, "bot_id", token.partition(":")[0])
        handle, bridge = plugin._make_outbound(api), message_bus.LocalChatBridge({})
        monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
        monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
        monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
        monkeypatch.setattr(message_bus, "publish_event", lambda _topic, event: asyncio.run(handle(dict(event))))
        events = queue.Queue()
        host = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, append_jsonl=append_jsonl, EVENT_Q=events,
                               send_with_budget=message_bus.send_with_budget)
        there = asked.startswith("tg:")
        transport = {"kind": "telegram", "conversation_id": "42", **({"bot_id": "123"} if asked.count(":") == 3 else {})}
        source = {"source": "skill:telegram", "transport": transport} if there else {"source": "web"}
        row, _ = message_bus.accept_local_message(
            bridge, tmp_path, "How is the shop page?", chat_id=42 if there else 1, user_id=42 if there else 1,
            client_message_id=asked, **source)
        ref = build_owner_message_ref(chat_id=row["chat_id"], client_message_id=asked, ts=row["ts"], text=row["text"])
        write_task_result(tmp_path, "turn", "running", chat_id=row["chat_id"], origin_message_ref=ref)
        bridge._chat_transports.clear()  # the room's binding may be gone by then (a restart)
        turn = SimpleNamespace(_last_progress_ts=None, _event_queue=events, _current_chat_id=row["chat_id"], _current_task_id="turn",
                               tools=SimpleNamespace(_ctx=SimpleNamespace(task_attempt=0)), _subagent_progress_meta=lambda _event: {})
        work = model_wait.TaskModelWait(task={"id": "turn", "origin_message_ref": ref}, drive_root=tmp_path,
                                        event_queue=queue.Queue(), worker_slot_held=False)
        work.reply_wait.emit_progress = tell = functools.partial(OuroborosAgent._emit_progress, turn)

        def shown():
            while not events.empty():
                delivery._handle_send_message(events.get_nowait(), host)
            read = {"HTML": plugin.markdown_to_telegram_html, "": str}
            texts = {mid: read[mode](text) for _chat, text, mode, mid in _Rec.sent}
            texts.update({mid: read[mode](text) for _chat, mid, text, mode in _Rec.edited})
            assert {chat for chat, *_rest in _Rec.sent} <= {42}
            return [(texts[mid], mid not in _Rec.muted) for *_rest, mid in _Rec.sent]

        return SimpleNamespace(wait=work.reply_wait, note=tell, shown=shown)

    return open_chat


@pytest.mark.parametrize("mirror", ["off", "on"])
@pytest.mark.parametrize("silent", ["off", "on"])
def test_the_chat_that_asked_shows_each_change_once_and_the_end_last(phone, clock, silent, mirror):
    """Silent mode mutes what goes on by itself and lets its next line replace it; the step only the owner can take rings
    and stays, and the end comes below it. Whether progress is mirrored changes none of that."""
    chat, loud = phone(TELEGRAM_SILENT_MODE=silent, TELEGRAM_MIRROR_PROGRESS=mirror), silent == "off"
    quota = "The reply is waiting: Codex has no quota left. The reset is expected at Dec 26 {} (UTC+03:00). " + RETRIES
    chat.note("Still no connection, 1 min", incident=chat.wait.on_connection(60.0, 60.0, confirm=False))
    lines = [("💬 Still no connection, 1 min", loud)]
    assert chat.shown() == lines
    # The engine is back and refuses: tomorrow's reset is told at the first look, a later one once it has lasted.
    for clock.passed, hour, news in ((0, 15, True), (0, 16, False), (60, 16, True)):
        chat.wait.on_access(_row(reset_at=_at((hour + 12) * 3600)), checked=True)  # it is noon there
        lines = [*(lines if loud else []), (quota.format(f"{hour}:00"), loud)] if news else lines
        assert chat.shown() == lines
    chat.wait.on_access(_row(source="claude", credential_profile_id="_home_", **SIGN_IN), checked=True)
    lines.append(("The reply is waiting: the Claude account _home_ needs a new sign-in. " + RESIGN, True))  # a name, no markup
    assert chat.shown() == lines
    chat.wait.left("main")
    _answer(chat.wait)
    assert chat.shown() == [*lines, (BACK, loud)]


@pytest.mark.parametrize("mirror", ["off", "on"])
@pytest.mark.parametrize("lost", [False, True], ids=["nothing lost", "a lost answer"])
def test_a_told_wait_and_a_short_outage_behind_it_end_in_one_line(phone, monkeypatch, tmp_path, lost, mirror):
    """Nobody was told of an outage this short as a wait, so the line that ends the told one is enough. The note of a lost
    answer takes its place: it alone says that a cost stays unknown."""
    chat = phone(TELEGRAM_MIRROR_PROGRESS=mirror)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: chat.wait.owner)
    chat.wait.on_access(_row(**SIGN_IN), checked=True)
    chat.wait.left("main")
    row = {"round_id": "e:round:1", "round": 1, "failure_code": "provider_outcome_unknown", "physical_attempt_id": "lost"}
    ctx = SimpleNamespace(task_metadata={}, _accumulated_usage={"execution_id": "e", "llm_call_refs": [row] if lost else []})
    facts = dict(drive_logs=tmp_path, task_id="turn", model="m", emit_progress=chat.note, round_idx=1)
    episode = loop_transport.reconcile_transport_wait(None, ctx, msg_present=False, error_kind="transport_unavailable", **facts)
    loop_transport.reconcile_transport_wait(episode, ctx, msg_present=True, error_kind="", **facts)
    told, *noted, end = [text for text, _loud in chat.shown()]
    assert "needs a new sign-in" in told and [note.partition(" — ")[0] for note in noted] == (
        ["💬 🌐 The request did not reach the provider"] if mirror == "on" and not lost else [])
    assert end == ("💬 1 lost answer; unreported cost remains unknown. Model answered. Resuming." if lost else BACK)


@pytest.mark.parametrize("module, read", [
    (project_dialogue, "resolve_owner_message_source"), (reply_wait, "handoff_row"), (reply_wait, "patch_handoff"),
], ids=["who asked", "what was told", "what is told now"])
def test_a_busy_store_costs_the_chat_one_look_not_the_whole_wait(phone, monkeypatch, module, read):
    """A quota can last for days: what cannot be read or recorded at one look is at the next."""
    chat, real, refusals = phone(), getattr(module, read), [StoreBusy("another writer holds it")]

    def busy_once(*args, **kwargs):
        if refusals:
            raise refusals.pop()
        return real(*args, **kwargs)

    monkeypatch.setattr(module, read, busy_once)
    for lines in (0, 1, 1):
        chat.wait.on_access(_row(**SIGN_IN), checked=True)
        assert len(chat.shown()) == lines and not refusals


def test_a_store_busy_at_delivery_loses_no_line(phone, monkeypatch, tmp_path):
    """The line carries the address that was proven before it was recorded as told, so its delivery reads none; a room that
    cannot be read yet is tried again before any row is written. The row keeps no address."""
    from ouroboros.projects_registry import RoomResolver

    chat, real, refusals = phone(), RoomResolver.__call__, [StoreBusy("another writer holds it", reason="contention")] * 2

    def busy_twice(self, *args, **kwargs):
        if refusals:
            raise refusals.pop()
        return real(self, *args, **kwargs)

    def busy(*_args, **_facts):
        raise StoreBusy("another writer holds it", reason="contention")

    monkeypatch.setattr(RoomResolver, "__call__", busy_twice)
    monkeypatch.setattr(chat_references, "turn_reply_transport", busy)
    monkeypatch.setattr(chat_references, "telegram_root_address", busy)
    for _look in range(3):
        chat.wait.on_access(_row(**SIGN_IN), checked=True)
        assert chat.shown() == [("The reply is waiting: the Codex account work needs a new sign-in. " + RESIGN, True)]
    [kept] = dialogue_store.iter_rows(tmp_path, "progress")
    assert "needs a new sign-in" in kept.row["content"] and "transport" not in kept.row and not refusals


@pytest.mark.parametrize("mirror", ["off", "on"])
@pytest.mark.parametrize("asked, token", [("web-1", "123:token"), ("tg:42:51", "123:token"), ("tg:123:42:51", "999:token")],
                         ids=["asked in the app", "no proven bot", "another bot now"])
def test_no_pinned_chat_stands_in_for_the_one_that_asked(phone, asked, token, mirror):
    """Chat 42 is the pinned chat in every case. A wait's line goes to the proven bot and chat or stays on the card; the
    ordinary notes of an outage keep the way they always had, mirrored or not."""
    chat = phone(asked=asked, token=token, TELEGRAM_MIRROR_PROGRESS=mirror)
    chat.wait.on_access(_row(**SIGN_IN), checked=True)
    chat.wait.left("main")
    _answer(chat.wait)
    assert chat.shown() == []
    for text, incident in (("Still waiting, 1 min", chat.wait.on_connection(60.0, 60.0, confirm=False)), ("Still waiting, 5 min", None),
                           ("Restored", chat.wait.answered(outage=True, lost=False)[1])):
        chat.note(text, incident=incident)
    ordinary = ["💬 Still waiting, 5 min"] if token.startswith("999") else ["💬 Still waiting, 1 min", "💬 Still waiting, 5 min", "💬 Restored"]
    assert [text for text, _loud in chat.shown()] == (ordinary if mirror == "on" else [])


def test_the_phone_reads_the_line_in_the_installs_language(phone, tmp_path, monkeypatch):
    """The account, the service and the time are the line's typed values: they stand in the translated phrase as they are."""
    words = reply_wait.REPLY_WAIT_NOTICE_TEMPLATES
    russian = {i18n_memory.key_text(words["auth_account"]): "Ответ ждёт: аккаунт {account} сервиса {service} нужно подключить заново.",
               i18n_memory.CODE_PREFIX + "notice.step.sign_in_again": "Войдите заново с карточки этой работы в приложении."}
    monkeypatch.setattr(i18n_memory, "current_language", lambda: "ru")
    i18n_memory.update_memory(tmp_path, "ru", lambda doc: (i18n_memory.apply_generated(
        doc, {key: {"text": text} for key, text in russian.items()}, model="mock"), doc)[1], create=True)
    chat = phone()
    chat.wait.on_access(_row(credential_profile_id="Work {service}", **SIGN_IN), checked=True)
    assert chat.shown() == [("Ответ ждёт: аккаунт Work {service} сервиса Codex нужно подключить заново. "
                             "Войдите заново с карточки этой работы в приложении.", True)]
