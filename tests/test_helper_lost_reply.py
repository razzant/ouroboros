"""A configured API helper whose model answer was lost: its parent hears of it once, reads what is known at every look,
and a finished work that nobody reads any more starts no new paid request (§6.3, §6.8).

The helper runs the real loop, retry door, wait and grant on a drive of its own; the provider is a fake whose requests
end as its script says. The helper's events go through the supervisor's own reducers and queue publication, and the
parent looks through its own tools. Every id, word and price is synthetic, and nothing leaves the process.
"""

from __future__ import annotations

import json
import queue as stdqueue
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import loop_transport, model_sleep, task_status
from ouroboros import usage_accounting as ua
from ouroboros.loop import run_llm_loop
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.control_task_results import _await_messages, _get_task_result, _wait_for_task, _wait_for_tasks
from ouroboros.tools.registry import ToolRegistry
from ouroboros.utils import utc_now_iso
from tests._budget_pause_exact_helpers import _install_queue
from tests.test_model_sleep import _ctx as _actor
from tests.test_model_sleep import _mail
from tests.test_native_task_wait import _limit, _notices
from tests.test_held_note_relay import _queued_llm
from tests._run_wait_shared import held_run, reads as reads
from tests.test_stream_timeout_repeat import Wire, WireLLM, attempts, ok_wire, timeout_wire, wire_env as wire_env, sleeps as sleeps

PARENT, HELPER, MODEL, ROOM = "work-root", "work-helper", "test-model", 7
ANSWER = "the helper's own answer"


class Provider:
    """``script``: how each request ends, ``lost`` (being sent, then no final reply) or ``unsent`` (it never left); then
    every request is answered. ``during(n)`` runs while request n is out."""

    def __init__(self, *script, during=None):
        self.script, self.during, self.asked = script, during, 0

    def default_model(self):
        return MODEL

    def chat(self, **_kwargs):
        from ouroboros.physical_attempt_context import check_wire_admission

        check_wire_admission(None, None, SimpleNamespace(attempt_id=f"attempt-{self.asked + 1}"))
        self.asked += 1
        if self.during:
            self.during(self.asked)
        if self.asked > len(self.script):
            return {"role": "assistant", "content": ANSWER}, {"prompt_tokens": 1, "completion_tokens": 1}
        lost = self.script[self.asked - 1] == "lost"
        try:
            raise RuntimeError("Connection error.") from (
                httpx.RemoteProtocolError("closed without response") if lost else httpx.ConnectError("no route"))
        except RuntimeError as exc:
            exc.physical_attempt_capture = ua.PhysicalAttemptCapture(
                attempt_id=f"attempt-{self.asked}", model=MODEL, provider="openrouter",
                state="dispatched" if lost else "released", candidate_measurement_kind="opaque")
            raise


class Work:
    """One root with one configured API helper, over the real live maps, reducers and published queue."""

    def __init__(self, root, monkeypatch, queue):
        self.root, self.monkeypatch, self.queue, self.bus = root, monkeypatch, queue, stdqueue.Queue()
        self.drive, self.notes, self.waits = root / "task_drives" / HELPER, [], 0
        (self.drive / "logs").mkdir(parents=True)
        self.live(PARENT)
        self.live(HELPER, parent_task_id=PARENT, delegation_role="subagent", child_drive_root=str(self.drive),
                  budget_drive_root=str(root))

    def live(self, task_id, *, chat_id=ROOM, meta=None, **task):
        root_task_id = PARENT if task.get("parent_task_id") else task_id
        write_task_result(self.root, task_id, "running", root_task_id=root_task_id, chat_id=chat_id, task_attempt=1, **task)
        self.holds_a_worker(task_id, meta, root_task_id=root_task_id, chat_id=chat_id, **task)

    def holds_a_worker(self, task_id, meta=None, **task):
        self.queue.RUNNING[task_id] = {
            "task": {"id": task_id, "type": "task", "_attempt": 1, **task},
            "attempt": 1, "worker_id": len(self.queue.RUNNING), "started_at": time.time(), "last_progress_at": time.time(),
            **(meta or {})}
        self.tick()

    def ends(self, task_id, status="completed", **fields):
        """The executor's own ending: it stamps when the work ended."""
        self.queue.RUNNING.pop(task_id, None)
        write_task_result(self.root, task_id, status, result="done", _terminal_observed=True, **fields)
        self.tick()

    def patch(self, task_id, **fields):
        from ouroboros.task_store import patch_document

        patch_document(self.root, task_id, lambda current: {**current, **fields})

    def tick(self):
        """One supervisor pass: the workers' live marks through their own reducers, then the queue publication."""
        from supervisor import events, queue_publication

        while not self.bus.empty():
            event = self.bus.get_nowait()
            if event.get("type") in ("main_llm_call_state", "cognitive_operation"):
                events.EVENT_HANDLERS[event["type"]](event, SimpleNamespace(RUNNING=self.queue.RUNNING, DRIVE_ROOT=self.root))
        assert queue_publication.publish_queue_changes() is not False

    def parent(self, task_id=PARENT):
        """A fresh context of a root, as each new process of it starts with."""
        ctx = _actor(self.root, task_id, root=task_id)
        ctx.task_metadata, ctx.event_queue = {"root_task_id": task_id}, self.bus
        return ctx

    def helper(self, kind="api_model"):
        from ouroboros.subagent_bootstrap import bootstrap_before_context, is_configured_api_child

        registry = ToolRegistry(repo_dir=self.root, drive_root=self.drive)
        task = {"id": HELPER, "type": "task", "parent_task_id": PARENT, "root_task_id": PARENT, "chat_id": ROOM,
                "drive_root": str(self.drive), "budget_drive_root": str(self.root),
                **({"configured_subagent": {"route": {"kind": kind}}} if kind else {})}
        ctx = registry._ctx
        ctx.task_id, ctx.task_attempt, ctx.task_metadata, ctx.event_queue = HELPER, 1, task, self.bus
        bootstrap_before_context(ctx, task, object())
        assert is_configured_api_child(ctx) is bool(kind)
        return registry

    def run(self, provider, *, on_wait=None, on_probe=None, kind="api_model"):
        """The helper's whole real loop; each slice of its wait is one supervisor pass, then ``on_wait(n)``."""
        def slept(_seconds, _wake):
            self.waits += 1
            self.tick()
            if on_wait:
                on_wait(self.waits)
            return False

        def reachable(*_args, **_kwargs):
            if on_probe:
                on_probe()
            return {"kind": "upstream_http", "status_code": 200}

        self.monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", slept)
        self.monkeypatch.setattr(loop_transport, "upstream_transport_reachable", reachable)
        text, self.usage, self.trace = run_llm_loop(
            messages=[{"role": "user", "content": "research"}], tools=self.helper(kind), llm=provider,
            drive_logs=self.drive / "logs", emit_progress=lambda said, **_facts: self.notes.append(said),
            incoming_messages=stdqueue.Queue(), task_type="task", task_id=HELPER, event_queue=self.bus, drive_root=self.drive)
        self.tick()
        return text

    def looks(self, ctx=None):
        """What each tool of the parent shows now of the helper's model requests: peek, get, and a wait that only looks."""
        from ouroboros.tools.join_ledger import _peek_task

        ctx = ctx or self.parent()
        texts = _peek_task(ctx, HELPER), _get_task_result(ctx, HELPER), _wait_for_task(ctx, HELPER, timeout_sec=0)
        shown = [text.partition("model_request")[2] for text in texts]
        return [json.JSONDecoder().raw_decode(tail[tail.index("{"):])[0] if tail else {} for tail in shown]

    def said(self):
        """The host's notes about lost answers in the tree's own ledger."""
        from ouroboros.task_tree_ledger import tree_ledger_rows

        return [row for row in tree_ledger_rows(PARENT) if (row.get("payload") or {}).get("type") == "model_reply_lost"]

    def network(self):
        rows = [json.loads(line) for line in (self.drive / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        return [(row["phase"], row.get("detail") or "") for row in rows if row.get("type") == "network_wait"]

    def no_taker(self):
        from supervisor.ended_work_helpers import answer_has_no_taker

        return answer_has_no_taker(self.helper()._ctx)


@pytest.fixture
def work(tmp_path, monkeypatch):
    from ouroboros import config, task_tree_ledger

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    for module in (config, task_tree_ledger):
        monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(task_status, "_SNAPSHOT_OWNERSHIP_FRESH_SEC", 600)  # a slow machine decides nothing here
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    for name in ("OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_FALLBACK"):
        monkeypatch.delenv(name, raising=False)
    return Work(tmp_path, monkeypatch, queue)


def _asleep(ctx, mode):
    """A real wait for the helper that sleeps, as its park saves it."""
    assert json.loads(_wait_for_task(ctx, HELPER, sleep_mode=mode))["reason"] == "sleep_armed"
    return json.loads(json.dumps(ctx._model_sleep))


# --- the parent hears of it -----------------------------------------------------------------------------------------


def test_last_redial_publishes_the_loss_without_sleeping(work, monkeypatch):
    monkeypatch.setattr(loop_transport, "dispatch_window", lambda *_: 2.0)
    observed = []

    def during(n):
        if n == 2:
            work.tick()
            observed.extend(work.looks())

    assert work.run(Provider("lost", during=during)) == ANSWER
    assert work.waits == 0
    (note,) = work.said()
    assert note["payload"]["next_try_at"] and note["payload"]["last_ended_request"] == "answer_lost"
    assert all(fact["state"] == "new_attempt" and fact["lost_answers"] == 1 for fact in observed) and len(observed) == 3


def _publications(monkeypatch):
    """What each publication of the helper's loop answered."""
    from ouroboros import task_tree_ledger as ledger

    recorded, publish = [], ledger.record_model_reply_lost
    monkeypatch.setattr(ledger, "record_model_reply_lost", lambda *args: recorded.append(publish(*args)) or recorded[-1])
    return recorded


@pytest.mark.parametrize("landed", [False, True], ids=["nothing-landed", "landed-unconfirmed"])
def test_only_a_confirmed_publication_is_remembered_and_only_while_live(work, monkeypatch, landed):
    from ouroboros import task_tree_ledger as ledger

    append, refused = ledger.append_jsonl, []

    def first_unconfirmed(*args, **kwargs):
        if refused:
            return append(*args, **kwargs)
        refused.append(landed and append(*args, **kwargs))
        return False

    monkeypatch.setattr(ledger, "append_jsonl", first_unconfirmed)
    recorded = _publications(monkeypatch)
    assert work.run(Provider("lost", "lost", "lost")) == ANSWER
    assert refused == [landed] and recorded == [False, True] and len(work.said()) == 1
    episode = loop_transport.TransportWaitEpisode(published_loss="confirmed")
    assert not episode.resumed(episode.carried(1, 2), 3, 4).published_loss


@pytest.mark.parametrize("damage", [b'{"ts": \n', b'{"ts": "cut off'], ids=["damaged-line", "unfinished-tail"])
def test_a_damaged_ledger_line_holds_back_no_note_and_stays_a_gap(work, monkeypatch, damage):
    """The note is told beside the damage, whose bytes stay as they are. What may end the helper still needs every line."""
    from ouroboros import task_tree_ledger as ledger

    path = ledger.tree_ledger_path(PARENT)
    path.parent.mkdir(parents=True)
    path.write_bytes(damage)
    recorded = _publications(monkeypatch)
    assert work.run(Provider("lost", "lost")) == ANSWER
    assert recorded == [True] and len(work.said()) == 1
    assert path.read_bytes().startswith(damage)
    assert sum(ledger._read_ledger(path).gaps.values()) == 1 and "coverage partial" in ledger.tree_ledger_tail_digest(PARENT)
    assert f"Host note about helper {HELPER}" in _wait_for_task(work.parent(), HELPER, timeout_sec=0)
    work.ends(PARENT)
    assert work.no_taker() is False


def test_a_lost_answer_ends_every_kind_of_wait_once(work):
    """Heard at the loss, before the first retry: by a parent asleep warm or cold and by one waiting in its slot. Further
    losses of that round add nothing, so a wait armed after the note was read sleeps on."""
    from ouroboros.native_task_wait import deliver_owed
    from supervisor.sleep_wake import _readiness

    def cold_pass(sleep):
        return _readiness(SimpleNamespace(DRIVE_ROOT=work.root), {"id": PARENT}, {"sleep": sleep})

    warm, slot, back, seen, in_slot = work.parent(), work.parent(), work.parent(), {}, []
    _asleep(warm, "warm")
    saved = _asleep(work.parent(), "cold")
    waiting = threading.Thread(target=lambda: in_slot.append(
        _wait_for_task(slot, HELPER, timeout_sec=60, sleep_mode="in_slot")))
    waiting.start()

    def on_wait(n):
        seen[n] = {"warm": model_sleep.wake_reason(warm, warm._model_sleep), "cold": cold_pass(saved), "notes": len(work.said())}
        if n == 1:
            waiting.join(20)
            seen["in slot at the loss"] = list(in_slot)
            back._pending_task_wait, messages = saved["task_wait"], []  # the cold sleeper's next process owes this result
            deliver_owed(_limit(back, messages))
            seen["delivered"], seen["again"] = _notices(messages), _asleep(back, "cold")
        seen[n]["read before"] = cold_pass(seen["again"])

    text = work.run(Provider("lost", "lost"), on_wait=on_wait)
    work.ends(HELPER)
    waiting.join(20)
    assert text == ANSWER and work.waits == 2
    assert seen[1] == {"warm": f"beacon:{HELPER}", "cold": f"beacon:{HELPER}", "notes": 1, "read before": ""}
    assert seen[2]["notes"] == 1 and seen[2]["read before"] == "", "one note a round, and none wakes twice"
    (heard,), (delivered,) = seen["in slot at the loss"], seen["delivered"]
    for told in (heard, delivered):
        assert "[CHILD_BEACONS]" in told and f"Host note about helper {HELPER}" in told
        assert "no final answer came back (RemoteProtocolError)" in told and "Whether the request arrived" in told
    (note,) = work.said()
    assert note["role"] == "system" and note["payload"]["next_try_at"] in note["text"]
    assert not (work.drive / "task_trees").exists(), "the note lies in the tree's own ledger, never on the helper's drive"


def test_a_loss_is_said_again_only_when_it_is_another_one(work):
    """A restored process repeats the loss it still waits after; a later round's loss is news. Its wait may also end first."""
    from ouroboros.task_tree_ledger import record_model_reply_lost

    clocks = {"next_try_at": "2099-01-01T00:00:00+00:00", "wait_ends_at": "2099-02-02T00:00:00+00:00"}
    for clock, at in clocks.items():
        ctx, facts = work.helper()._ctx, {"loss_id": f"until {clock}", "cause": "ReadError", clock: at}
        assert [record_model_reply_lost(ctx, MODEL, {**facts, "lost_answers": count}) for count in (1, 2)] == [True, True]
        note = work.said()[-1]
        assert note["payload"] == {"type": "model_reply_lost", "model": MODEL, **facts, "lost_answers": 1}
        assert [told for told in clocks.values() if told in note["text"]] == [at] and facts["cause"] in note["text"]
    assert len(work.said()) == 2


@pytest.mark.parametrize("measured", [False, True], ids=["unmeasured", "measured"])
def test_parent_sees_the_first_live_dispatch_before_any_reply(wire_env, work, monkeypatch, measured):
    """Observe both sides of the actual ledger mark with an offline stream that answers on its first try."""
    from ouroboros import physical_attempt_context

    first, seen = ok_wire(ANSWER), {}
    check = physical_attempt_context.check_wire_admission

    def observe():
        work.tick()
        (row,) = attempts(wire_env)
        seen[row["state"]] = work.looks()

    def reserved(request, candidate, reservation):
        observe()
        check(request, candidate, reservation)

    monkeypatch.setattr(physical_attempt_context, "check_wire_admission", reserved)
    first.on_read = observe
    llm = WireLLM(first)
    if measured:
        from dataclasses import replace
        from ouroboros import config
        from tests._context_fit_fixtures import _plan

        registry = work.helper()
        registry._ctx.context_fit_plan = replace(_plan(preferred=config.get_context_mode()), model=llm.default_model(),
                                                 provider="openrouter", model_role="main")
        monkeypatch.setattr(work, "helper", lambda kind: registry)
    assert work.run(llm) == ANSWER
    assert bool(attempts(wire_env)[0].get("physical_context")) is measured
    assert len(llm.sent) == 1 and work.said() == [] and work.looks() == [{}, {}, {}]
    assert set(seen) == {"reserved", "dispatched"}
    assert all(peek == got == waited for peek, got, waited in seen.values())
    before, during = seen["reserved"][0], seen["dispatched"][0]
    assert before["state"] == "active_call" and before["request_dispatched"] is None
    assert before["ledger_state"] == "unobserved" and before["attempt_started_at"]
    assert during == {**before, "ledger_state": "dispatched", "request_dispatched": True,
                      "provider_receipt": "unconfirmed"}


def test_every_look_says_what_is_known_now(work):
    """Peek, get and a wait's result say the same: how the last request ended and why, how many answers are lost, when the
    next try is due, or that it is out and whether it was handed to the connection. Nothing of it outlives the answer."""
    seen = {}

    def during(n):
        work.tick()
        seen[f"request {n}"] = work.looks()
        if n == 2:  # the ledger's own dispatch frame of this call, through the same reducer
            call = work.queue.RUNNING[HELPER]["active_llm_call"]
            work.bus.put({"type": "main_llm_call_state", "task_id": HELPER, **call, "phase": "dispatched",
                          "context_attempt": {"attempt_id": "attempt-2", "ledger_state": "dispatched"}})
            work.tick()
            seen["request 2 sent"] = work.looks()

    text = work.run(Provider("lost", "unsent", "lost", during=during),
                    on_wait=lambda n: seen.update({f"wait {n}": work.looks()}))
    seen["after"] = work.looks()
    assert text == ANSWER
    assert all(peek == got == waited for peek, got, waited in seen.values()), seen
    facts = {when: shown[0] for when, shown in seen.items()}
    assert facts["after"] == {}
    assert facts["request 1"]["attempt_started_at"] and facts["request 1"]["request_dispatched"] is None
    known = {when: tuple(fact.get(key) for key in ("state", "lost_answers", "last_ended_request", "cause"))
             for when, fact in facts.items() if fact}
    assert known == {
        "request 1": ("active_call", None, None, None),
        "wait 1": ("connection_wait", 1, "answer_lost", "RemoteProtocolError"),
        "request 2": ("new_attempt", 1, "answer_lost", "RemoteProtocolError"),
        "request 2 sent": ("new_attempt", 1, "answer_lost", "RemoteProtocolError"),
        "wait 2": ("connection_wait", 1, "not_sent", "transport_unavailable"),
        "request 3": ("new_attempt", 1, "not_sent", "transport_unavailable"),
        "wait 3": ("connection_wait", 2, "answer_lost", "RemoteProtocolError"),
        "request 4": ("new_attempt", 2, "answer_lost", "RemoteProtocolError")}
    assert all(("next_try_at" in fact) == when.startswith("wait") for when, fact in facts.items())
    assert [facts[when]["request_dispatched"] for when in ("request 2", "request 2 sent", "request 3")] == [None, True, None]
    assert facts["request 2 sent"]["provider_receipt"] == "unconfirmed"
    assert facts["wait 1"]["since"] == facts["request 2 sent"]["since"]
    assert all(("waiting_for" in fact) == when.startswith("wait") for when, fact in facts.items())


def test_an_active_call_uses_only_its_own_dispatch_frame():
    from supervisor.task_model_wait import model_request

    identity = {"task_attempt": 1, "execution_id": "e", "round_id": "e:round:2", "llm_call_id": "llm", "call_attempt": 1}
    sent = {**identity, "attempt_id": "a", "ledger_state": "dispatched"}
    row = {"task": {"parent_task_id": PARENT}, "attempt": 1, "active_llm_call": {**identity, "started_at": 1.0},
           "model_request": {"task_attempt": 1, "round_id": "e:round:1", "lost_answers": 3, "cause": "old"}}
    for wrong in identity:
        other = {**sent, wrong: 2 if isinstance(identity[wrong], int) else "other"}
        fact = model_request({**row, "context_attempt": other})
        assert fact["request_dispatched"] is None and "cause" not in fact and "lost_answers" not in fact, wrong
    assert not model_request({**row, "context_attempt": sent, "attempt": 2})
    assert not model_request({**row, "task": {}, "context_attempt": sent})
    released = model_request({**row, "context_attempt": {**sent, "ledger_state": "released", "previous": sent}})
    assert released["request_dispatched"] is False and released["ledger_state"] == "released"


def test_a_stale_or_foreign_fact_is_never_published():
    """The fact holds while its wait's lease lives or its round's next request is out, for the attempt that owns the row."""
    from supervisor.task_model_wait import published_waits

    lease = {"kind": "connection_wait", "until_ts": 100.0, "task_attempt": 1}
    row = {"attempt": 1, "active_operation_leases": {"wait": lease},
           "model_request": {"round_id": "e:round:1", "loss_id": "a", "lost_answers": 1, "operation_id": "wait", "task_attempt": 1}}
    out = {"task_attempt": 1, "round_id": "e:round:1", "started_at": 200.0}
    assert published_waits(row, 99.0) == {"model_request": {"state": "connection_wait", "lost_answers": 1}, "awaits": []}
    assert published_waits({**row, "active_llm_call": out}, 999.0)["model_request"]["state"] == "new_attempt"
    for name, stale in {
        "the lease ran out with nothing sent": (row, 101.0), "another attempt owns the row": ({**row, "attempt": 2}, 99.0),
        "a later round asks": ({**row, "active_llm_call": {**out, "round_id": "e:round:2"}}, 999.0),
        "malformed": ({**row, "model_request": "lost"}, 99.0),
    }.items():
        assert published_waits(*stale)["model_request"] == {}, name
    slot = {"kind": "in_slot_wait", "until_ts": 100.0, "wait_for_tasks": ["b", "a"]}
    assert [published_waits({"active_operation_leases": {"slot": slot}}, now)["awaits"] for now in (99.0, 101.0)] == [["a", "b"], []]


@pytest.mark.parametrize("script, kind", [("unsent", "api_model"), ("lost", "")])
def test_nothing_new_happens_without_a_lost_answer_of_a_configured_helper(work, script, kind):
    """A request that never left is no loss, and only a configured API helper's route is its parent's choice: no note, and
    the wait goes on by its ordinary rules, whatever became of the root."""
    provider = Provider(script, script)
    text = work.run(provider, kind=kind, on_wait=lambda n: work.ends(PARENT) if n == 1 else None)
    assert (text, provider.asked, work.said()) == (ANSWER, 3, [])


# --- a finished work starts no new paid request ---------------------------------------------------------------------


@pytest.mark.parametrize("when, script, asked", [
    ("while its request was out", ("lost",), 1), ("during the check of the connection", ("lost",), 1),
    ("while an unsent request waited", ("lost", "unsent"), 2)])
def test_a_finished_work_with_no_reader_starts_no_new_request(work, when, script, asked):
    """Read at the loss, at the end of each wait and at wire admission. The
    helper says why it ended, and its lost answer stays an unknown outcome."""
    provider = Provider(*script, during=(lambda n: work.ends(PARENT)) if "out" in when else None)
    text = work.run(provider, on_probe=(lambda: work.ends(PARENT)) if "check" in when else None,
                    on_wait=(lambda n: work.ends(PARENT) if n == 2 else None) if "unsent" in when else None)
    reason = "The work it helped has ended and nothing waits for this answer, so no new request was started."
    assert provider.asked == asked
    assert "1 lost answer; unreported cost remains unknown." in text and reason in text and "own limits" not in text
    assert any(reason in note for note in work.notes)
    assert work.network()[-1] == ("ended", "work_finished")


def test_an_answer_already_on_its_way_is_taken(work):
    provider = Provider("lost", during=lambda n: work.ends(PARENT) if n == 2 else None)
    assert work.run(provider) == ANSWER and provider.asked == 2


def _continued(work, *, admitted=True):
    """The root ended at its provider and its Continue is claimed, as the owner's button does it."""
    from ouroboros.owner_continue import claim_on_predecessor, mark_claim_admitted, successor_id

    work.patch(PARENT, status="failed", reason_code="provider_unavailable")
    successor = successor_id(PARENT, "press")
    claim_on_predecessor(work.root, PARENT, "press", {
        "verb": "continue", "binding_version": 1, "predecessor_task_id": PARENT, "action_nonce": "press",
        "successor_task_id": successor, "cause": "provider_unavailable"})
    if admitted:
        mark_claim_admitted(work.root, PARENT, "press")
    return successor


def _loses(work, loss_id, *, by=HELPER):
    """The host's note about one more lost answer of a helper."""
    from ouroboros.task_tree_ledger import record_model_reply_lost

    ctx = work.helper()._ctx
    ctx.task_id = by
    assert record_model_reply_lost(ctx, MODEL, {"loss_id": loss_id, "next_try_at": "soon"})


def _wakes(work, ctx, reason):
    """The armed message sleep ends for ``reason``: the context that woke and the host rows it reads."""
    from ouroboros import budget_pause, owner_wait

    messages, sleep = [], json.loads(json.dumps(ctx._model_sleep))
    if sleep["mode"] == "warm":
        ctx.owner_wait_callback = owner_wait._sleep_wake
        owner_wait.wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    else:
        ctx = work.parent(ctx.task_id)
        budget_pause._resume_disclosure(ctx, {"reason": budget_pause.REASON_SLEEP, "sleep": sleep,
                                             "sleep_ready": {"reason": reason}}, {}, {"consumed_at": time.time()}, {}, messages)
    return ctx, "\n".join(m["content"] for m in messages)


@pytest.mark.parametrize("mode", ["warm", "cold"])
@pytest.mark.parametrize("continued", [False, True])
def test_a_named_message_sleep_reports_one_loss_on_return(work, mode, continued):
    from supervisor.sleep_wake import _readiness

    actor = _continued(work) if continued else PARENT
    if continued:
        work.live(actor, chat_id=99)
    ctx = work.parent(actor)
    assert json.loads(_await_messages(ctx, tasks=[HELPER], mode=mode))["reason"] == "sleep_armed"
    sleep = json.loads(json.dumps(ctx._model_sleep))
    _loses(work, "one")
    reason = _readiness(work.queue, {"id": actor}, {"sleep": sleep})
    assert reason == model_sleep.wake_reason(ctx, sleep) == f"beacon:{HELPER}"
    ctx, text = _wakes(work, ctx, reason)
    assert text.count("[CHILD_BEACONS]") == text.count("Host note about helper") == 1
    assert "[CHILD_BEACONS]" not in _wait_for_task(ctx, HELPER, timeout_sec=0)
    assert json.loads(_await_messages(ctx, tasks=[HELPER], mode="cold"))["reason"] == "sleep_armed"
    assert not _readiness(work.queue, {"id": actor}, {"sleep": ctx._model_sleep})


@pytest.mark.parametrize("retried", [False, True], ids=["its-own", "of-its-retry"])
@pytest.mark.parametrize("mode", ["at-call", "warm", "cold"])
def test_a_named_end_brings_the_loss_nobody_read(work, mode, retried):
    """The retry can answer before the parent looks: the end of the named helper hides no unread loss, and tells it once."""
    from supervisor.sleep_wake import _readiness

    ctx, emitter = work.parent(), "work-retry" if retried else HELPER
    if retried:
        work.live(emitter, parent_task_id=PARENT, supersedes_task_id=HELPER, original_task_id=HELPER)
        work.patch(HELPER, status="interrupted", superseded_by=emitter, retry_task_id=emitter)
    if mode != "at-call":
        assert json.loads(_await_messages(ctx, tasks=[HELPER], mode=mode))["reason"] == "sleep_armed"
    _loses(work, "one", by=emitter)
    work.ends(emitter)
    ended = f"task:{HELPER}:completed"
    if mode == "at-call":
        told = json.loads(_await_messages(ctx, tasks=[HELPER]))
        assert told["woke_by"] == ended and [row["task_id"] for row in told["early_return"]["beacons"]] == [emitter]
    else:
        assert _readiness(work.queue, {"id": PARENT}, {"sleep": ctx._model_sleep}) == ended
        ctx, text = _wakes(work, ctx, ended)
        assert f"task {HELPER} reaching completed" in text
        assert text.count("[CHILD_BEACONS]") == text.count(f"Host note about helper {emitter}") == 1
    again = json.loads(_await_messages(ctx, tasks=[HELPER]))
    assert again["woke_by"] == ended and "early_return" not in again
    assert "[CHILD_BEACONS]" not in _wait_for_task(ctx, HELPER, timeout_sec=0)


def test_named_helpers_that_ended_together_hide_no_loss_of_each_other(work):
    names = [HELPER, "second"]
    work.live("second", parent_task_id=PARENT)
    for name in names:
        _loses(work, "one", by=name)
        work.ends(name)
    told = json.loads(_await_messages(work.parent(), tasks=names))["early_return"]
    assert [row["task_id"] for row in told["beacons"]] == names and told["beacons_remaining"] == 0


def test_an_unreadable_ledger_is_said_beside_a_named_end(work):
    from ouroboros import task_tree_ledger as ledger

    ctx = work.parent()
    _loses(work, "one")
    work.ends(HELPER)
    path = ledger.tree_ledger_path(PARENT)
    path.rename(path.with_name("aside"))
    path.mkdir()  # no regular file: every read of it fails
    told = json.loads(_await_messages(ctx, tasks=[HELPER]))
    assert told["woke_by"] == f"task:{HELPER}:completed" and told["beacon_read_failed"] is True
    path.rmdir()
    path.with_name("aside").rename(path)
    assert len(json.loads(_await_messages(ctx, tasks=[HELPER]))["early_return"]["beacons"]) == 1


# --- one hearing for wait_task and delegate_wait --------------------------------------------------------------------


def _waits_on_run(work, ctx):
    """``delegate_wait`` on the parent's own quiet run: the wake it publishes, or the sleep it arms."""
    from ouroboros import delegate_supervision

    held_run(work.root, "leaf", PARENT)
    ctx._model_sleep = ctx._pending_task_wait = None
    result = delegate_supervision.run_wait(ctx, "leaf", sleep_mode="warm")
    return result, json.loads(result.text)


def _beacons(wake):
    return [event["beacon"]["text"] if event["beacon"]["role"] != "system" else event["beacon"]["payload"]["loss_id"]
            for event in wake.get("wake_events") or () if event["type"] == "child_attention_beacon"]


def _reads(ctx, result):
    """The whole wake in the transcript, then the saved state its acknowledgement waits for."""
    from ouroboros import delegate_supervision

    row = {"result_meta": {"tool_result_meta": dict(result.meta or {})}}
    delegate_supervision.deliver_wake(ctx, row, {"result": result.text}, result.text)
    assert delegate_supervision.acknowledge_pending_wake(ctx, result.text)


def _run_readiness(work, ctx):
    """Why the armed sleep on the run is ready: for the live sleeper, and for the supervisor that has only its saved row."""
    from supervisor.sleep_wake import _readiness

    sleep = json.loads(json.dumps(ctx._model_sleep))
    task = {"id": PARENT, "metadata": {"root_task_id": PARENT}}
    return {model_sleep.wake_reason(ctx, ctx._model_sleep), _readiness(work.queue, task, {"sleep": sleep})}


def test_what_wait_task_told_wakes_no_delegate_wait(work, reads):
    ctx = work.parent()
    _loses(work, "one")
    assert "[CHILD_BEACONS]" in _wait_for_task(ctx, HELPER, timeout_sec=0)
    assert _waits_on_run(work, ctx)[1]["reason"] == "sleep_armed"
    assert _run_readiness(work, ctx) == {""}
    _loses(work, "two")
    assert _run_readiness(work, ctx) == {f"coordination:{HELPER}"}
    assert _beacons(_waits_on_run(work, ctx)[1]) == ["two"]


def test_what_delegate_wait_told_is_news_to_no_other_wait(work, reads):
    """Only the wake read whole counts. A published one, or its cut view, leaves the loss unread and is replayed."""
    from ouroboros import delegate_supervision
    from ouroboros.native_task_wait import child_attention

    ctx = work.parent()
    _loses(work, "one")
    result, wake = _waits_on_run(work, ctx)
    assert _beacons(wake) == ["one"]
    delegate_supervision.deliver_wake(ctx, {"result_meta": {"tool_result_meta": dict(result.meta or {})}},
                                      {"result": "cut", "result_partial": True}, "cut")
    assert child_attention(ctx, [HELPER], tree=PARENT) and child_attention(ctx, [HELPER])
    result, replay = _waits_on_run(work, ctx)
    assert replay["replay_of"] and replay["supervision_wake_id"] == wake["supervision_wake_id"] and _beacons(replay) == ["one"]
    _reads(ctx, result)
    assert "[CHILD_BEACONS]" not in _wait_for_task(ctx, HELPER, timeout_sec=0)
    assert json.loads(_await_messages(ctx, tasks=[HELPER]))["reason"] == "sleep_armed"
    assert _waits_on_run(work, ctx)[1]["reason"] == "sleep_armed" and _run_readiness(work, ctx) == {""}


def test_a_loss_and_an_ordinary_beacon_keep_apart_whatever_their_times(work, reads, monkeypatch):
    """A note is stamped before its append: one written late can carry an earlier time than what was read already."""
    from ouroboros import task_tree_ledger as ledger

    ctx, now = work.parent(), ["2026-01-02T00:00:00+00:00"]
    monkeypatch.setattr(ledger, "utc_now_iso", lambda: now[0])
    ledger.tree_ledger_append(PARENT, "question", "ordinary", task_id=HELPER)
    result, wake = _waits_on_run(work, ctx)
    assert _beacons(wake) == ["ordinary"]
    _reads(ctx, result)
    now[0] = "2026-01-01T00:00:00+00:00"
    _loses(work, "late")
    result, wake = _waits_on_run(work, ctx)
    assert _beacons(wake) == ["late"]
    _reads(ctx, result)
    now[0] = "2026-01-04T00:00:00+00:00"
    _loses(work, "newest")
    result, wake = _waits_on_run(work, ctx)
    assert _beacons(wake) == ["newest"]
    _reads(ctx, result)
    now[0] = "2026-01-03T00:00:00+00:00"
    ledger.tree_ledger_append(PARENT, "question", "next", task_id=HELPER)
    assert _beacons(_waits_on_run(work, ctx)[1]) == ["next"]


def test_continue_gets_only_the_named_host_fact_in_the_original_tree(work, monkeypatch):
    from ouroboros import task_tree_ledger as ledger
    from supervisor.sleep_wake import _readiness

    actor = _continued(work)
    work.live(actor)
    work.live("other", parent_task_id=PARENT)
    warm, cold, slot = work.parent(actor), work.parent(actor), work.parent(actor)
    _asleep(warm, "warm")
    assert json.loads(_wait_for_tasks(cold, [HELPER], sleep_mode="cold"))["reason"] == "sleep_armed"
    ledger.tree_ledger_append(PARENT, "question", "private question", task_id=HELPER)
    assert not model_sleep.wake_reason(warm, warm._model_sleep)
    monkeypatch.setattr(ledger, "DATA_DIR", work.root / "another-installation")
    assert ledger.record_model_reply_lost(work.helper()._ctx, MODEL, {"loss_id": "one", "next_try_at": "soon"})
    assert model_sleep.wake_reason(warm, warm._model_sleep) == f"beacon:{HELPER}"
    assert _readiness(work.queue, {"id": actor}, {"sleep": cold._model_sleep}) == f"beacon:{HELPER}"
    assert "[CHILD_BEACONS]" not in _wait_for_task(slot, "other", timeout_sec=0)
    peer = work.parent()
    peer.task_id = "other"  # same tree, no parent authority
    assert "[CHILD_BEACONS]" not in _wait_for_task(peer, HELPER, timeout_sec=0)
    assert not model_sleep.wake_reason(peer, {"tasks": [HELPER]})
    assert not model_sleep.wake_reason(slot, {"tasks": ["other"]})
    (note,) = json.loads(_wait_for_tasks(slot, [HELPER], timeout_sec=0))["early_return"]["beacons"]
    assert note["payload"]["type"] == "model_reply_lost"
    assert "[CHILD_BEACONS]" not in _wait_for_task(slot, HELPER, timeout_sec=0)
    assert not ledger.tree_ledger_path(PARENT).exists()
    work.patch(PARENT, continued_by={**load_task_result(work.root, PARENT)["continued_by"], "binding_sha256": "broken"})
    assert not model_sleep.wake_reason(warm, warm._model_sleep)


def test_a_late_loss_of_the_effective_retry_keeps_ordinary_beacons_separate(work, monkeypatch):
    from ouroboros import task_tree_ledger as ledger

    ctx, retry = work.parent(), "work-retry"
    work.live(retry, parent_task_id=PARENT, supersedes_task_id=HELPER, original_task_id=HELPER)
    work.patch(HELPER, status="interrupted", superseded_by=retry, retry_task_id=retry)
    ledger.tree_ledger_append(PARENT, "question", "ordinary", task_id=retry)
    assert "ordinary" in _wait_for_task(ctx, retry, timeout_sec=0)
    monkeypatch.setattr(ledger, "utc_now_iso", lambda: "2000-01-01T00:00:00Z")
    helper = work.helper()._ctx
    helper.task_id = retry
    assert ledger.record_model_reply_lost(helper, MODEL, {"loss_id": "late", "next_try_at": "soon"})
    ready = json.loads(_await_messages(ctx, tasks=[HELPER]))
    assert ready["woke_by"] == f"beacon:{retry}"
    assert ready["early_return"]["beacons"][0]["payload"]["loss_id"] == "late"
    assert "[CHILD_BEACONS]" not in _wait_for_task(ctx, retry, timeout_sec=0)
    ledger.tree_ledger_append(PARENT, "question", "original question", task_id=HELPER)
    assert not model_sleep.wake_reason(ctx, {"tasks": [HELPER]})
    assert "original question" in _wait_for_task(ctx, HELPER, timeout_sec=0)
    assert f"Host note about helper {retry}" in _wait_for_task(work.parent(), HELPER, timeout_sec=0)


def test_a_continued_work_still_takes_the_late_answer(work):
    """The real case: the root failed at its provider, was continued, and the successor read the helper's late answer."""
    told = {}

    def on_wait(n):
        if n == 1:
            work.ends(PARENT, "failed", reason_code="provider_unavailable")
        elif n == 2:
            told["successor"] = _continued(work)
            work.live(told["successor"], chat_id=99)  # in no shared room: its claim alone keeps the helper

    provider = Provider("lost", "lost", "lost")
    text = work.run(provider, on_wait=on_wait)
    assert (text, provider.asked) == (ANSWER, 4)
    write_task_result(work.root, HELPER, "completed", result=text)
    assert ANSWER in _get_task_result(work.parent(told["successor"]), HELPER)


def _follow_up(work, *, origin="another-work", text="look around", enabled=True):
    from supervisor.queue_schedules import _scheduled_tasks_path

    path = _scheduled_tasks_path(work.root)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "tasks": [{
        "id": "followup-x", "source": "task_followup", "enabled": enabled, "timezone": "UTC",
        "trigger": {"kind": "once", "run_at": "2099-01-01T00:00:00+00:00"},
        "task": {"type": "task", "text": text, "metadata": {"origin_task_id": origin, "origin_root_task_id": origin}}}]}))


def _decides(work, disposition):
    from ouroboros.tools.join_ledger import _child_result_sha256
    from ouroboros.tools.task_tree import _tree_note

    said = _tree_note(work.parent(), "decision", "chosen", payload={
        "type": "child_result_disposition", "child_task_id": HELPER, "disposition": disposition,
        "child_result_sha256": _child_result_sha256(task_status.load_effective_task_result(work.root, HELPER))})
    assert said.startswith("OK"), said


def _elsewhere(work, wait):
    """A root of another room that waits for the helper by its real tool, as its live row publishes it."""
    ctx = work.parent("elsewhere")
    if wait == "cold":
        write_task_result(work.root, "elsewhere", "running", root_task_id="elsewhere", chat_id=8)
        work.queue.PENDING.append({"id": "elsewhere", "type": "task", "root_task_id": "elsewhere", "chat_id": 8,
                                   "_budget_pause": {"reason": "sleep", "sleep": _asleep(ctx, "cold")}})
        work.queue.persist_queue_snapshot(reason="test")
    elif wait == "warm":
        work.live("elsewhere", chat_id=8, meta={"owner_wait": {"state": "waiting", "sleep": _asleep(ctx, "warm")}})
    else:
        work.live("elsewhere", chat_id=8)
        model_sleep.declare_in_slot_wait(ctx, "tasks:1", time.time() + 600, task_ids=[HELPER])
        work.tick()


def _middle(work, meta=None):
    """The helper turns out to be a helper's helper, and the one above it lives."""
    work.live("work-middle", parent_task_id=PARENT, meta=meta)
    work.patch(HELPER, parent_task_id="work-middle")


def _torn(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"ts": \n')


def _repeating():
    """The live marks of a work that repeats its own lost request."""
    return {"active_operation_leases": {"w": {"kind": "connection_wait", "until_ts": time.time() + 600, "task_attempt": 1}},
            "model_request": {"lost_answers": 1, "operation_id": "w", "task_attempt": 1}}


KEEPS = {
    "its root can be continued": lambda work: work.patch(PARENT, status="failed", reason_code="provider_unavailable"),
    "a Continue of its root is bound": lambda work: _continued(work, admitted=False),
    "its root was continued": _continued,
    "its root still owes its upkeep": lambda work: work.patch(PARENT, root_phase_checkpoint={"post_task_synthesis": "running"}),
    "its root still holds a worker with a loss": lambda work: work.holds_a_worker(PARENT, _repeating(), root_task_id=PARENT, chat_id=ROOM),
    "a malformed Continue claim": lambda work: work.patch(PARENT, continued_by={"state": "bound"}),
    "its root has not let go of its worker": lambda work: work.holds_a_worker(PARENT, root_task_id=PARENT, chat_id=ROOM),
    "nobody saw when its root ended": lambda work: work.patch(PARENT, terminal_time=None),
    "a review of its root is open": lambda work: work.monkeypatch.setattr(
        "ouroboros.review_operation.task_has_live_review_operation", lambda *_a, **_k: True),
    "a sibling has another request in flight": lambda work: work.live(
        "sibling", parent_task_id=PARENT, meta={
            **_repeating(), "model_request": {**_repeating()["model_request"], "round_id": "e:round:1"},
            "active_llm_call": {"round_id": "e:round:1", "task_attempt": 1, "started_at": time.time()}}),
    "a healthy sibling works": lambda work: work.live("sibling", parent_task_id=PARENT),
    "a sibling without a live row works": lambda work: write_task_result(
        work.root, "sibling", "running", parent_task_id=PARENT, root_task_id=PARENT),
    "its own helper works": lambda work: work.live("below", parent_task_id=HELPER),
    "the helper above it works": _middle,
    "the helper above it repeats its own lost request": lambda work: _middle(work, _repeating()),
    "its parent is a work of another tree": lambda work: (
        work.live("elsewhere", chat_id=8), work.patch(HELPER, parent_task_id="elsewhere")),
    "a work elsewhere waits for it in its slot": lambda work: _elsewhere(work, "in_slot"),
    "a work elsewhere waits for it asleep warm": lambda work: _elsewhere(work, "warm"),
    "a work elsewhere waits for it asleep cold": lambda work: _elsewhere(work, "cold"),
    "a work started from the closed one runs": lambda work: work.live(
        "elsewhere", chat_id=8, metadata={"origin_task_id": PARENT, "origin_root_task_id": PARENT}),
    "a root of its room works": lambda work: work.live("next-turn"),
    "the closed work booked a follow-up": lambda work: _follow_up(work, origin=PARENT),
    "a follow-up names it": lambda work: _follow_up(work, text=f"read {HELPER} when it ends"),
    "its parent deferred the decision": lambda work: _decides(work, "deferred"),
    "somebody wrote to it since": lambda work: _mail(work.drive, HELPER, "one more thing"),
    "it was resumed since": lambda work: work.patch(HELPER, budget_pause={
        "grant": {"authority": "explicit_resume", "granted_at": utc_now_iso()}}),
    "the queue was not seen lately": lambda work: work.monkeypatch.setattr(task_status, "_SNAPSHOT_OWNERSHIP_FRESH_SEC", -1),
    "a letter cannot be read": lambda work: _torn(work.drive / "memory" / "owner_mailbox" / f"{HELPER}.jsonl"),
    "a line of the ledger cannot be read": lambda work: _torn(work.root / "task_trees" / PARENT / "blackboard.jsonl"),
    "the schedules cannot be read": lambda work: _torn(work.root / "state" / "scheduled_tasks.json"),
    "its root's record is unknown": lambda work: work.patch(HELPER, root_task_id="nobody", parent_task_id="nobody"),
}


@pytest.mark.parametrize("fact", KEEPS)
def test_one_fact_or_one_doubt_keeps_the_helper_going(work, fact):
    assert work.no_taker() is False, "its root still works"
    work.ends(PARENT)
    assert work.no_taker() is True
    KEEPS[fact](work)
    assert work.no_taker() is False


IDLE = {
    "a root of another room works": lambda work: work.live("elsewhere", chat_id=8),
    "a sibling has ended": lambda work: (work.live("sibling", parent_task_id=PARENT), work.ends("sibling")),
    "a sibling only repeats its own lost request": lambda work: work.live("sibling", parent_task_id=PARENT, meta=_repeating()),
    "the helper above it has ended": lambda work: (_middle(work), work.ends("work-middle")),
    "a letter came while the work went on": lambda work: _mail(work.drive, HELPER, "one more thing"),
    "its parent decided about its result": lambda work: _decides(work, "irrelevant"),
    "another work booked a follow-up": _follow_up,
    "the follow-up is switched off": lambda work: _follow_up(work, origin=PARENT, enabled=False),
}


@pytest.mark.parametrize("fact", IDLE)
def test_what_asks_for_no_answer_holds_no_helper(work, fact):
    IDLE[fact](work)
    work.ends(PARENT)
    assert load_task_result(work.root, HELPER)["status"] == "running"
    assert work.no_taker() is True


@pytest.mark.parametrize("timeout", [False, True], ids=["broken-stream", "provider-timeout"])
@pytest.mark.parametrize("reader", ["none", "waiting", "continued", "in-flight"])
def test_helper_retry_at_wire_admission(wire_env, work, sleeps, timeout, reader, monkeypatch):
    """Finish while the retry is being assembled, after reservation. The scripted endpoint counts sends beside the real ledger."""
    from ouroboros import physical_attempt_context

    first = timeout_wire() if timeout else Wire(read_error=httpx.RemoteProtocolError("lost"))
    second = ok_wire(ANSWER)
    llm = WireLLM(first, second)
    check = physical_attempt_context.check_wire_admission
    seen = []

    def admit(request, candidate, reservation):
        seen.append(reservation.attempt_id)
        if len(seen) == 2:
            if reader == "in-flight":
                second.on_read = lambda: work.ends(PARENT)
            else:
                work.ends(PARENT)
                if reader == "waiting":
                    _elsewhere(work, "in_slot")
                elif reader == "continued":
                    _continued(work)
        check(request, candidate, reservation)

    monkeypatch.setattr(physical_attempt_context, "check_wire_admission", admit)
    text = work.run(llm)
    rows = attempts(wire_env)
    assert len(seen) == len(rows) == 2
    if reader == "none":
        assert len(llm.sent) == 1
        assert rows[-1]["state"] == "released"
        if timeout:
            assert "nothing waits for this answer" in work.usage["terminal_host_notice"]
            assert work.trace["timeout_repeat"]["repeat"]["attempt_custody_state"] == "released"
        else:
            assert "nothing waits for this answer" in text
            assert "1 lost answer" in text and work.network()[-1] == ("ended", "work_finished")
    else:
        assert len(llm.sent) == 2 and text == ANSWER


@pytest.mark.parametrize("timeout", [False, True])
def test_root_finishes_while_the_retry_waits_in_the_model_queue(wire_env, work, sleeps, monkeypatch, timeout):
    from ouroboros import model_concurrency as mc

    monkeypatch.setattr(mc, "_chosen_cap", lambda: 1)
    first = timeout_wire() if timeout else Wire(read_error=httpx.RemoteProtocolError("lost"))
    llm = _queued_llm(mc._queue_root(), first, ok_wire(ANSWER), queued=(2,), during=lambda: work.ends(PARENT))
    text = work.run(llm)
    assert llm.calls == 2 and len(llm.sent) == 1
    assert [row["state"] for row in attempts(wire_env)] == ["unresolved", "released"]
    assert "nothing waits for this answer" in (work.usage["terminal_host_notice"] if timeout else text)
