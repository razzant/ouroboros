"""``/review`` reaches the worker through ONE queue door for every entry (decision 3A).

The agent's tool event, the Web selector (``/review <row>`` over the message bus)
and Telegram's bare ``/review`` all end in
``queue_deep_self_review_task(..., reviewer=...)``: the named row rides the task
to the worker, an empty name runs the Main model, and the acknowledgement — or
the refusal of a row that is not enabled — lands in the chat that asked.
"""

from __future__ import annotations

import types

import pytest

from tests.test_git_review_preflight_gate import _roster


@pytest.fixture()
def door(tmp_path, monkeypatch):
    from supervisor import queue, state

    state.init(tmp_path)
    state.save_state({})  # an initialized install: only explicit init creates state (#1307)
    queue.init(tmp_path)
    pending: list = []
    monkeypatch.setattr(queue, "PENDING", pending)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "QUEUE_SEQ_COUNTER_REF", {"value": 0})
    state.update_state(lambda live: live.update(owner_chat_id=1))
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    sent: list = []
    monkeypatch.setattr(queue, "send_with_budget",
                        lambda chat_id, text, **kw: sent.append((chat_id, text, kw.get("system_type"))) or notices.append(
                            (kw.get("progress_meta") or {}).get("notice")))
    notices: list = []
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)
    monkeypatch.setattr("supervisor.workers._worker_pool_execution_state",
                        lambda: {"available": True, "disabled_reason": ""})
    return types.SimpleNamespace(queue=queue, pending=pending, sent=sent, notices=notices)


def test_a_named_row_rides_the_task_and_the_ack_names_it(door, monkeypatch):
    _roster(monkeypatch)
    tid = door.queue.queue_deep_self_review_task("owner:/review", force=True, chat_id=7, reviewer=" api-scout ")
    [task] = door.pending
    assert (task["id"], task["type"], task["chat_id"], task["reviewer"]) == (tid, "deep_self_review", 7, "api-scout")
    assert door.sent == [(7, "Deep self-review is queued; reviewer: api-scout.", "deep_self_review_queued")]
    # Its task id and its origin (``owner:/review``) are details, never words; the row's name is never translated.
    assert door.notices == [{"code": "deep_self_review_queued", "details": f"task {tid}; requested as owner:/review",
                             "template": "Deep self-review is queued; reviewer: {reviewer}.",
                             "values": {"reviewer": "api-scout"}}]


def test_no_name_runs_the_main_model(door):
    tid = door.queue.queue_deep_self_review_task("owner:/review", force=True, chat_id=7)
    assert door.pending[0]["reviewer"] == ""
    assert door.sent == [(7, "Deep self-review is queued; reviewer: Main.", "deep_self_review_queued")]
    assert door.notices[0]["details"] == f"task {tid}; requested as owner:/review"


def test_a_named_review_keeps_its_reviewer_in_the_saved_queue(door, monkeypatch):
    """A /review saved for Restart keeps the row it named (``_PENDING_FIELDS``): the restored task runs that reviewer,
    never the Main model."""
    from supervisor import queue_publication, queue_snapshot

    _roster(monkeypatch)
    door.queue.queue_deep_self_review_task("owner:/review", force=True, chat_id=7, reviewer="api-scout")
    with door.queue._queue_lock:
        [row] = queue_publication._capture("probe")["pending"]
    assert queue_snapshot._saved_pending_task(row)["reviewer"] == "api-scout"


def test_an_unconfirmed_admission_names_its_task_and_advises_nothing(door, monkeypatch):
    """#2799: a review neither confirmed nor refused is neither queued nor refused in words: one row says so with its
    task id and its reviewer in the words themselves (Telegram sends no details), and no step. The row keeps the
    reviewer it was asked for, and its ordinary mark rides its admission (``mark``), never a write after it."""
    _roster(monkeypatch)
    asked = []
    monkeypatch.setattr(door.queue, "enqueue_with_admission_receipt", lambda task, **kw: asked.append((task, kw)) or {
        **task, "_admission_uncertain": "its scheduled receipt could not be read back"})
    assert door.queue.queue_deep_self_review_task("owner:/review", force=True, chat_id=7, reviewer="api-scout") is None
    [(task, kwargs)] = asked
    assert (task["reviewer"], kwargs.get("mark")) == ("api-scout", "deep_self_review_enqueued")
    said = "Could not confirm that the deep self-review was queued (task {task_id}); reviewer: {reviewer}."
    values = {"task_id": task["id"], "reviewer": "api-scout"}
    assert door.sent == [(7, said.format(**values), "task_start_unconfirmed")]
    assert door.notices == [{"code": "deep_self_review_unconfirmed",
                             "details": "its scheduled receipt could not be read back",
                             "template": said, "values": values}]


@pytest.mark.parametrize("enabled, name", [(False, "api-scout"), (True, "nobody")])
def test_a_row_that_is_not_enabled_is_refused_in_the_asking_chat(door, monkeypatch, enabled, name):
    _roster(monkeypatch, enabled=enabled)
    assert door.queue.queue_deep_self_review_task("owner:/review", force=True, chat_id=7, reviewer=name) is None
    assert door.pending == []
    [(chat, text, kind)] = door.sent
    assert (chat, kind) == (7, "deep_self_review_unavailable")
    assert text == "Deep self-review could not be queued for this reviewer row."
    [notice] = door.notices
    assert notice["step"] == "choose_reviewer"
    assert notice["details"].startswith(f"reviewer {name!r} is not an enabled catalog row"), "its cause: the details"


@pytest.mark.parametrize("blocked", ["worker_pool_unavailable", "billing_authority_unavailable"])
def test_only_a_disabled_worker_pool_is_answered_with_restart(door, monkeypatch, blocked):
    """Restart restores a disabled worker pool and nothing else: an unreadable money
    ledger refuses the review with its own reason and no ``/restart`` advice."""
    if blocked == "worker_pool_unavailable":
        monkeypatch.setattr("supervisor.workers._worker_pool_execution_state",
                            lambda: {"available": False, "disabled_reason": "worker_readiness_exhausted"})
        expected = {"code": "deep_self_review_not_admitted", "step": "restart", "details": "worker_readiness_exhausted"}
    else:
        def unreadable(*_a, **_k):
            raise OSError("simulated unreadable money ledger")

        monkeypatch.setattr("ouroboros.usage_admission.ledger_billing_binding", unreadable)
        expected = {"code": "deep_self_review_not_admitted", "details": "billing_authority_unavailable"}
    assert door.queue.queue_deep_self_review_task("owner:/review", force=True, chat_id=7) is None
    assert door.pending == []
    assert door.sent == [(7, "Deep self-review could not be queued.", "deep_self_review_unavailable")]
    assert door.notices == [expected], "only the disabled pool's notice names Restart as its step"


def test_the_tool_event_hands_the_reviewer_to_the_queue():
    from supervisor.events_runtime_controls import _handle_deep_self_review_request

    handed: list = []
    sup = types.SimpleNamespace(queue_deep_self_review_task=lambda **kw: handed.append(kw))
    _handle_deep_self_review_request({"type": "deep_self_review_request", "reason": "look again",
                                      "reviewer": "api-scout", "model": "openai/fake-reviewer"}, sup)
    _handle_deep_self_review_request({"type": "deep_self_review_request", "reason": "mine"}, sup)
    assert [(kw["reason"], kw["reviewer"]) for kw in handed] == [("look again", "api-scout"), ("mine", "")]
    assert all(kw["origin"]["work_kind"] == "consciousness" for kw in handed)


@pytest.mark.parametrize("source, chat, text, reviewer", [
    ("web", 1, "/review api-scout", "api-scout"),  # the Web selector's frame
    ("web", 1, "/review", ""),
    ("telegram", 42, "/review", ""),  # Telegram has no selector: the Main model
])
def test_every_owner_entry_reaches_the_one_queue_door(monkeypatch, source, chat, text, reviewer):
    import server
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "record_inbound_message", lambda *_a, **_k: None)
    state = {"owner_id": 5, "owner_chat_id": 1, "owner_external_id": 5, "owner_external_chat_id": 42}
    handed: list = []
    ctx = types.SimpleNamespace(
        load_state=lambda: dict(state), update_state=lambda fn: fn(dict(state)),
        send_with_budget=lambda *_a, **_k: pytest.fail("no reply: the queue door answers"),
        queue_deep_self_review_task=lambda **kw: handed.append(kw), consciousness=None, kill_workers=None)
    update = {"update_id": 1, "message": {"chat": {"id": chat}, "from": {"id": 5}, "text": text, "source": source,
                                          "client_message_id": "cm-review"}}
    server._handle_bridge_update_batch(types.SimpleNamespace(), [update], 0, ctx, [0])
    # The submission rides along so the door's rows settle only this message's Sending.
    assert handed == [{"reason": "owner:/review", "force": True, "chat_id": chat, "reviewer": reviewer,
                       "client_message_id": "cm-review", "origin": {"work_kind": "owner"}}]


def test_the_worker_runs_the_named_row_and_links_its_record(tmp_path, monkeypatch):
    import ouroboros.agent as agent_module
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.tools import review_change

    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir()
    (drive / "memory").mkdir(parents=True)
    (drive / "logs").mkdir()
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", lambda **_k: ([], {}))
    answers: list = []
    monkeypatch.setattr(agent_module, "emit_task_results", lambda *a, **_k: answers.append(a[5]))
    seen: dict = {}

    def system_review(ctx, **kwargs):
        seen.update(kwargs)
        return {"record_id": "rec-1", "report": "REPORT",
                "usage": {"resolved_model": "openai/fake-reviewer", "cost": 0.0}}

    monkeypatch.setattr(review_change, "run_system_review", system_review)
    agent = OuroborosAgent(Env(repo_dir=repo, drive_root=drive))
    task = {"id": "dsr-q", "type": "deep_self_review", "chat_id": 1, "text": "owner:/review", "reviewer": "api-scout"}
    agent.handle_task(task)
    assert seen["reviewer"] == "api-scout"
    assert answers[-1] == "REPORT\n\nReview record: rec-1 (surface=system)"

    # A row disabled between the queue's check and the worker: the typed unavailable text.
    def refused(ctx, **kwargs):
        raise review_change.ReviewChangeArgumentError("reviewer 'api-scout' is not an enabled catalog row (disabled)")

    monkeypatch.setattr(review_change, "run_system_review", refused)
    agent.handle_task({**task, "id": "dsr-q2"})
    assert answers[-1].startswith("Deep self-review is unavailable: reviewer 'api-scout' is not an enabled catalog row")
