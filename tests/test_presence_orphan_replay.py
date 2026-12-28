"""A lost presence turn is neither spoken nor final, and its retry never regenerates it.

Whether a lost attempt's model/tool work and sends took effect is unproven — absent receipts,
logs or ledger rows are no proof of no effect — so a retry of an event whose persisted row is
RUNNING, INTERRUPTED or the reconciler's placeholder of a begun turn fails closed before any agent exists
(``presence_attempt_outcome_unknown``; the Host answers 409 ``retained``) until a canonical terminal
replays. A turn with no start or terminal can still run. A terminal that cannot identify its
event stays intact and the Host rejects the resend.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import hashlib
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros import agent_task_pipeline as pipeline
from ouroboros import dialogue_store
from ouroboros.gateway import host_service
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.outcomes import infra_failed_axes
from ouroboros.presence_runner import (
    PresenceTurnError,
    PresenceTurnGate,
    _cached_result,
    _live_task_rows,
    _previous_turn_path,
    _read_previous_turn,
    _stable_numeric_id,
    _task_id,
    _turn_sends,
    presence_result_from_stored,
    presence_event_identity,
    presence_turn_is_live,
    run_presence_turn,
)
from ouroboros.task_results import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_RUNNING,
    is_reconciled_presence_placeholder,
    load_task_result,
    presence_turn_never_began,
    reopen_reconciled_presence_placeholder,
    write_task_result,
)
from ouroboros.task_status import execution_owner_record, reconcile_orphaned_running_tasks
from tests.conversation_carrier_support import lone_host_world as lone_host_world  # noqa: F401 -- fixture
from tests.presence_legacy_helpers import _finish_presence
from ouroboros.utils import append_jsonl
from tests.test_host_service_api import _seed_presence_behavior, _seed_token
from tests.test_presence_runner import _admission, _event
from tests._store_shared import result_signature

_PRESENCE_METADATA = {"source": "presence", "presence": {"binding_id": "1" * 32, "delivery_reporting_version": 0}}
_NOW = 1_800_000_000.0  # 2027-01-15T08:00:00Z, the fresh queue snapshot's own time
_OUTCOME_UNKNOWN = "presence_attempt_outcome_unknown"


def _sweep(tmp_path, monkeypatch, task_id, status=STATUS_RUNNING, *, seed=True, boot="2026-05-28T00:00:02+00:00",
           metadata=_PRESENCE_METADATA, **fields):
    """A managed Presence-related row with real pool ownership, then a worker restart.

    Inline turns are exercised through the real producer in test_inline_execution_status.
    """
    with monkeypatch.context() as patch:
        patch.setattr(time, "time", lambda: _NOW)
        if seed:
            write_task_result(tmp_path, task_id, status, result="Task is running.",
                              ts="2026-05-28T00:00:00+00:00", metadata=dict(metadata),
                              execution_owner=execution_owner_record(tmp_path, {"id": task_id}, "pooled"), **fields)
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / "state" / "queue_snapshot.json").write_text(
            '{"ts": "2027-01-15T08:00:00+00:00", "pending": [], "running": []}', encoding="utf-8")
        events = tmp_path / "logs" / "events.jsonl"
        append_jsonl(events, {"ts": "2026-05-28T00:00:01+00:00", "type": "llm_round", "task_id": task_id})
        append_jsonl(events, {"ts": boot, "type": "worker_boot"})
        healed = reconcile_orphaned_running_tasks(tmp_path)
    return healed, load_task_result(tmp_path, task_id)


def _reconciled(tmp_path, monkeypatch, task_id, status=STATUS_RUNNING, **kwargs):
    # Historical placeholders must remain readable after the false inline-orphan
    # inference is repaired. Seed their stored shape, not the now-invalid inference.
    existing = load_task_result(tmp_path, task_id) or {}
    reason = "interrupted_retry_lost" if status == STATUS_INTERRUPTED else "orphaned_running_after_worker_restart"
    row = write_task_result(tmp_path, task_id, STATUS_FAILED, reason_code=reason,
                           status_reconciled_from=status, outcome_axes=infra_failed_axes(reason),
                           metadata=kwargs.get("metadata", existing.get("metadata", dict(_PRESENCE_METADATA))),
                           result="Task is running.\n\nTASK_ORPHAN_RECONCILED: historical host placeholder")
    assert row["status"] == STATUS_FAILED and row["status_reconciled_from"] == status
    assert row["reason_code"] == ("interrupted_retry_lost" if status == STATUS_INTERRUPTED
                                  else "orphaned_running_after_worker_restart")
    assert "TASK_ORPHAN_RECONCILED" in row["result"] and not row.get("terminal_origin")
    return row


def test_reconciled_turn_replays_silent_while_completed_legacy_row_still_speaks(tmp_path, monkeypatch):
    row = _reconciled(tmp_path, monkeypatch, "orphan-turn")
    replay = presence_result_from_stored(row, "orphan-turn")
    assert replay.outcome == "silent" and replay.text == ""
    assert _cached_result(tmp_path, "orphan-turn") is None
    # The unknown-origin compatibility path itself survives for completed rows.
    legacy = presence_result_from_stored({"status": "completed", "result": "Old reply", "metadata": {}}, "old")
    assert legacy.outcome == "message" and legacy.text == "Old reply"


@pytest.mark.parametrize("status", [STATUS_RUNNING, STATUS_INTERRUPTED])
def test_reopen_moves_the_host_mark_aside_exactly_once(tmp_path, monkeypatch, status):
    row = _reconciled(tmp_path, monkeypatch, "orphan-turn", status)
    from ouroboros.task_store import patch_document  # an earlier attempt's reading never stands for the re-run's
    patch_document(tmp_path, "orphan-turn", lambda current: {**current, "read_spans": {"room": "5", "spans": [[1, 2]]}})
    assert reopen_reconciled_presence_placeholder(tmp_path, "orphan-turn") is True
    reopened = load_task_result(tmp_path, "orphan-turn")
    assert reopened["status"] == STATUS_RUNNING and reopened["metadata"] == row["metadata"]
    assert reopened["superseded_placeholder"] == {
        "status": STATUS_FAILED, "reason_code": row["reason_code"], "status_reconciled_from": status,
        "ts": row["ts"], "result": row["result"][-500:],
        # the failed transition's terminal-projection provenance goes aside with the mark
        "canonical_terminal_projection_origin": "terminal_transition",
        "terminal_time": {"v": 1, "occurred_at": None, "source": "unknown",
                          "attempt": dict.fromkeys(("task_attempt", "_attempt", "started_at",
                                                    "metadata_attempt", "metadata_task_attempt"))},
    }
    assert "terminal_time" not in reopened  # reopening cannot inherit the failed attempt's clock
    for cleared in ("reason_code", "outcome_axes", "artifact_status", "artifact_bundle", "result",
                    "status_reconciled_from", "canonical_terminal_projection_origin"):
        assert cleared not in reopened
    assert reopened["read_spans"] == {"room": None, "spans": [], "events": [], "messages": []}  # the re-run starts empty
    # A running row is no placeholder: the transition cannot fire twice.
    before = result_signature(tmp_path, "orphan-turn")
    assert reopen_reconciled_presence_placeholder(tmp_path, "orphan-turn") is False
    assert result_signature(tmp_path, "orphan-turn") == before


def _outcome_failure(tmp_path, monkeypatch):
    healed, row = _sweep(tmp_path, monkeypatch, "axes-turn", reason_code="provider_unavailable",
                         outcome_axes=infra_failed_axes("provider_unavailable"))
    # task_status: a RUNNING row whose own axes already failed is marked from those axes.
    assert healed == 1 and row["status"] == STATUS_FAILED and row["status_reconciled_from"] == STATUS_RUNNING
    assert row["reason_code"] == "provider_unavailable" and "TASK_ORPHAN_RECONCILED" not in row["result"]
    return "axes-turn"


def _ordinary_failure(tmp_path, _monkeypatch):
    write_task_result(tmp_path, "failed-turn", STATUS_FAILED, result="Authored partial reply",
                      terminal_origin="model_final", reason_code="round_limit",
                      metadata={**_PRESENCE_METADATA, "presence_outcome": "message"})
    return "failed-turn"


def _non_presence_orphan(tmp_path, monkeypatch):
    _reconciled(tmp_path, monkeypatch, "ordinary-task", metadata={"source": "web"})
    return "ordinary-task"


@pytest.mark.parametrize("seed", [_outcome_failure, _ordinary_failure, _non_presence_orphan])
def test_only_the_orphan_placeholder_of_a_presence_turn_reopens(tmp_path, monkeypatch, seed):
    task_id = seed(tmp_path, monkeypatch)
    before = result_signature(tmp_path, task_id)
    assert reopen_reconciled_presence_placeholder(tmp_path, task_id) is False
    assert result_signature(tmp_path, task_id) == before
    if seed is _ordinary_failure:
        assert _cached_result(tmp_path, task_id) is not None  # the model's own terminal replays
    elif seed is _outcome_failure:
        # A host infrastructure terminal answered nothing: it is never reopened as a placeholder, and
        # replay keeps the event with the transport instead of acknowledging it as silent.
        with pytest.raises(PresenceTurnError) as refused:
            _cached_result(tmp_path, task_id)
        assert refused.value.code == "presence_attempt_outcome_unknown"
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="Late answer")
    assert load_task_result(tmp_path, task_id)["status"] == STATUS_FAILED  # sticky terminal unchanged


def _complete(task, reply, drive_root):
    """The real pipeline's terminal write for *task*: an accepted presence_finish, then emit_task_results."""
    task["_skip_post_task_synthesis"] = True
    ctx = SimpleNamespace(task_contract=task["task_contract"], task_metadata=task["metadata"],
                          task_id=task["id"], drive_root=drive_root)
    if task["task_contract"].get("capability_ceiling"):
        _finish_presence(ctx, "message", reply)
    ctx._presence_completion_accepted = True
    pending: list = []
    pipeline.emit_task_results(
        SimpleNamespace(drive_root=drive_root, repo_dir=drive_root), None, None, pending, task, reply,
        {"terminal_origin": "model_final"}, {"tool_calls": [], "reasoning_notes": []}, 0.0,
        drive_root / "logs", ctx=ctx,
    )
    return pending


def _answering_agent(calls, reply, drive_root, *, during=None, lost=False):
    """Real durable pipeline: the RUNNING start write, then the terminal write (or a lost worker)."""

    class Agent:
        def handle_task(self, task):
            calls.append(task)
            task["_skip_post_task_synthesis"] = True
            write_task_result(drive_root, task["id"], STATUS_RUNNING, metadata=task["metadata"],
                              result="Task is running.", ts="2026-05-28T00:00:00+00:00" if lost else "")
            if during is not None:
                during(task)
            if lost:
                raise RuntimeError("worker lost")
            return _complete(task, reply, drive_root)

    return Agent()


def _chat_rows(drive_root):
    chat = drive_root / "logs" / "chat.jsonl"
    return dialogue_test.log_rows(chat)


def _attempt_body(row):
    # Only the observation append receipt and its write timestamp may change.
    return {key: value for key, value in (row or {}).items()
            if key not in {"presence_recovery_recorded", "updated_at"}}


def _recovery_rows(drive_root, task_id):
    rows = [row for row in _chat_rows(drive_root)
            if row.get("summary_id") == f"presence-retained:{task_id}"]
    assert len(rows) <= 1
    if rows:
        row = rows[0]
        assert (row["type"], row["summary_kind"], row["direction"], row["text"]) == (
            "task_summary", "host_task_facts", "system", "")
        assert row["outcome_final"] is False and row["outcome_authority"] == "retained_presence_observation"
        facts = row["presence_recovery"]
        assert facts["code"] == _OUTCOME_UNKNOWN and facts["turn_ref"] == task_id
        assert row["status"] == facts["recorded_status"]
        assert not {"outcome", "text", "ok"} & facts.keys()
        stored = load_task_result(drive_root, task_id)
        assert stored["presence_recovery_recorded"] == {"summary_id": row["summary_id"], "written_at": row["ts"]}
        presence = (stored.get("metadata") or {}).get("presence") or {}
        event = presence.get("event") or {}
        assert row["source_event"] == event
        assert facts["source_event_id"] == str(event.get("source_event_id") or "")
        assert facts["conversation_key"] == str(event.get("conversation_key") or "")
        if isinstance(presence.get("observed_text"), str):
            assert row["source_text"] == presence["observed_text"]
    return rows


def _trace(drive_root, task_id, conversation_key=_event().conversation_key):
    """Keep execution, pointer and dialogue exact apart from the checked observation receipt."""
    pointer = _previous_turn_path(drive_root, conversation_key)
    chat_id = _stable_numeric_id("presence-conversation", conversation_key)
    retained = _recovery_rows(drive_root, task_id)
    dialogue = [item for item in _chat_rows(drive_root)
                if (item.get("task_id") == task_id or item.get("chat_id") == chat_id) and item not in retained]
    return (_attempt_body(load_task_result(drive_root, task_id)), pointer.read_bytes() if pointer.exists() else None, dialogue)


def _retry_kwargs(tmp_path, built, *, version=1, reply="Regenerated answer", **overrides):
    """A retry whose agent factory records every build: a refused retry must fail before the first."""
    calls: list = []

    def factory(**kwargs):
        built.append(kwargs)
        return _answering_agent(calls, reply, tmp_path)

    return dict(admission=_admission(), event=replace(_event(), delivery_reporting_version=version),
                repo_dir=tmp_path, drive_root=tmp_path, agent_factory=factory, gate=PresenceTurnGate(1), **overrides)


def _refused(kwargs):
    """Retain unresolved custody by the original turn without another generation."""
    task_id, root = _task_id(kwargs["admission"], kwargs["event"]), kwargs["drive_root"]
    existing = load_task_result(root, task_id) or {}
    signature = result_signature(root, task_id)
    with pytest.raises(PresenceTurnError) as raised:
        run_presence_turn(**kwargs)
    assert (raised.value.code, raised.value.field, raised.value.turn_ref, raised.value.disposition) == (
        _OUTCOME_UNKNOWN, "source_event_id", task_id, "retained")
    assert len(_recovery_rows(root, task_id)) == 1
    if existing.get("presence_recovery_recorded"):
        assert result_signature(root, task_id) == signature


def _assert_fails_closed(tmp_path, task_id, kwargs, built):
    """Two refusals, one factual observation, no agent or inherited execution effects."""
    before = _trace(tmp_path, task_id, kwargs["event"].conversation_key)
    for _second in (False, True):  # a second retry is refused exactly like the first, never promoted
        _refused(kwargs)
        assert built == [] and not presence_turn_is_live(task_id)
        assert _trace(tmp_path, task_id, kwargs["event"].conversation_key) == before
    assert _cached_result(tmp_path, task_id) is None  # still no result to replay


def _prior_sends(tmp_path, task_id):
    """The receipt facts a lost attempt left in the live generation, settled by the runner's own rule."""
    return _turn_sends(_live_task_rows(tmp_path, task_id, _event().conversation_key))


@pytest.mark.parametrize(("status", "version"), [
    pytest.param(STATUS_RUNNING, 0, id='running-0'),
    pytest.param(STATUS_INTERRUPTED, 1, id='interrupted-1'),
])
def test_reconciled_turn_fails_closed_and_is_never_regenerated(tmp_path, monkeypatch, status, version):
    """Formerly the placeholder re-ran with 'what the lost attempt sent' as model context. That context
    cannot prove the lost model/tool work had no effect, so the retry is refused and the host mark stays."""
    task_id = _task_id(_admission(), _event())
    row = _reconciled(tmp_path, monkeypatch, task_id, status)
    assert _cached_result(tmp_path, task_id) is None  # the placeholder is still not a result
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built, version=version), built)
    stored = load_task_result(tmp_path, task_id)
    assert is_reconciled_presence_placeholder(stored) and _attempt_body(stored) == _attempt_body(row)  # never reopened, never moved aside
    assert "superseded_placeholder" not in stored


def test_reconciler_repersist_keeps_the_placeholder(tmp_path, monkeypatch):
    row = _reconciled(tmp_path, monkeypatch, "orphan-turn")
    write_task_result(tmp_path, "orphan-turn", STATUS_FAILED, result=row["result"],
                      status_reconciled_from=row["status_reconciled_from"])
    assert load_task_result(tmp_path, "orphan-turn")["status_reconciled_from"] == STATUS_RUNNING
    assert _cached_result(tmp_path, "orphan-turn") is None


def test_ordinary_failed_turn_still_replays_and_stays_failed(tmp_path):
    task_id = _task_id(_admission(), _event())
    write_task_result(tmp_path, task_id, STATUS_FAILED, result="Authored partial reply",
                      terminal_origin="model_final", reason_code="round_limit",
                      metadata={**_PRESENCE_METADATA, "presence_outcome": "message",
                                "presence_result_text": "Authored partial reply",
                                "presence_event_identity": presence_event_identity(_admission().binding_id, _event())})
    calls: list = []
    result = run_presence_turn(admission=_admission(), event=_event(), repo_dir=tmp_path, drive_root=tmp_path,
                               agent_factory=lambda **_kw: _answering_agent(calls, "New answer", tmp_path),
                               gate=PresenceTurnGate(1))
    assert calls == [] and result.outcome == "message" and result.text == "Authored partial reply"
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="New answer")
    assert load_task_result(tmp_path, task_id)["status"] == STATUS_FAILED
    # A failed row whose origin is unknown is host text, never a reply.
    write_task_result(tmp_path, "unknown-origin", STATUS_FAILED, result="Error during processing",
                      metadata=dict(_PRESENCE_METADATA))
    assert presence_result_from_stored(load_task_result(tmp_path, "unknown-origin"), "unknown-origin").text == ""


@pytest.mark.parametrize("origin", ["", "host_notice", "host_salvage"])
def test_failed_deferred_turn_keeps_its_work_reference(tmp_path, origin):
    write_task_result(tmp_path, "deferred-turn", STATUS_FAILED, result="Host diagnostic", terminal_origin=origin,
                      metadata={**_PRESENCE_METADATA, "presence_outcome": "deferred",
                                "presence_work_ref": "presence-work-1"})
    replay = _cached_result(tmp_path, "deferred-turn")
    assert (replay.outcome, replay.text, replay.work_ref) == ("deferred", "", "presence-work-1")


def test_reconciled_non_presence_task_keeps_the_sticky_terminal(tmp_path, monkeypatch):
    _reconciled(tmp_path, monkeypatch, "ordinary-task", metadata={"source": "web"})
    write_task_result(tmp_path, "ordinary-task", STATUS_COMPLETED, result="Late answer")
    row = load_task_result(tmp_path, "ordinary-task")
    assert row["status"] == STATUS_FAILED and row["status_reconciled_from"] == STATUS_RUNNING


_HOST_EVENT_ID = "telegram:bot-1:42"


def _host(tmp_path, agents):
    """The real Host over the real runner; each turn builds the next queued agent (an exception raises)."""
    _seed_token(tmp_path, skill="telegram-bot", token="presence-token",
                permissions=["presence"], manifest_permissions=["presence"])
    binding_id = _seed_presence_behavior(tmp_path)

    def factory(**_kw):
        agent = agents.pop(0)
        if isinstance(agent, BaseException):
            raise agent
        return agent

    def run_real_presence(**kwargs):
        return run_presence_turn(repo_dir=tmp_path, drive_root=tmp_path, agent_factory=factory,
                                 gate=PresenceTurnGate(1), **kwargs)

    app = create_host_service_app(tmp_path, presence_runner=run_real_presence)
    return app, binding_id


def _host_body(binding_id, source_event_id=_HOST_EVENT_ID):
    return {"binding_id": binding_id, "delivery_reporting_version": 1, "event": {
        "source_event_id": source_event_id, "provider": "telegram", "account_id": "bot-1",
        "conversation_id": "room-1", "thread_id": "topic-1", "conversation_key": "ignored",
        "actor": {"platform_actor_id": "user-7"}, "conversation": {}, "message": {"message_id": "42"},
        "text": "Hello",
    }}


def _host_post(tmp_path, agents):
    app, binding_id = _host(tmp_path, agents)
    client = TestClient(app)

    def post(source_event_id=_HOST_EVENT_ID):
        return client.post("/presence/turn", headers={"X-Skill-Token": "presence-token"},
                           json=_host_body(binding_id, source_event_id))

    task_id = "presence-" + hashlib.sha256(f"{binding_id}\0{_HOST_EVENT_ID}".encode("utf-8")).hexdigest()[:24]
    return app.state.host_service_context, post, task_id


def _host_refused(response, task_id):
    body = response.json()
    assert response.status_code == 409 and body["ok"] is False and not body.get("text"), body
    assert (body["code"], body["disposition"], body["field"], body["turn_ref"]) == (
        _OUTCOME_UNKNOWN, "retained", "source_event_id", task_id)
    assert "outcome" not in body and body["delivery_reporting_version"] == 1


@pytest.mark.parametrize("prior_send", [None, "delivered", "uncertain"])
@pytest.mark.usefixtures("lone_host_world")  # its Host serves alone over tmp_path
def test_host_replay_of_a_lost_turn_is_retained_never_a_rerun(tmp_path, monkeypatch, prior_send):
    """Through POST /presence/turn: a lost v1 attempt, retries before and after the reconciler, a second
    retry — all refused, whatever the lost attempt's receipts said. Formerly the placeholder re-ran with
    the prior sends as context; a confirmed send, an unconfirmed one or none proves nothing about the rest."""
    agents: list = []
    ctx, post, task_id = _host_post(tmp_path, agents)
    recorder = ctx.presence_deliveries
    sweeps = []

    def lost_attempt_effects(task):
        if prior_send:  # the lost attempt had already reported one transport send
            recorder.record("telegram-bot", {
                "schema_version": 1, "delivery_id": "send:early", "part_id": "0", "state": prior_send,
                "provider": "telegram", "account_id": "bot-1", "conversation_id": "room-1", "thread_id": "topic-1",
                "text": "Early part", "format": "markdown", "message": {"provider_message_id": "501"},
                "origin": {"kind": "tool", "task_id": task["id"], "source_event_id": _HOST_EVENT_ID},
            })
        # stale by clock and by a later boot, but executing in this process: the live set protects it
        sweeps.append(_sweep(tmp_path, monkeypatch, task["id"], seed=False, boot="2027-01-15T07:59:00+00:00")[0])
        assert load_task_result(tmp_path, task["id"])["status"] == STATUS_RUNNING

    calls: list = []
    agents.append(_answering_agent(calls, "", tmp_path, during=lost_attempt_effects, lost=True))
    assert post().status_code == 500 and load_task_result(tmp_path, task_id)["status"] == STATUS_RUNNING
    assert sweeps == [0] and len(calls) == 1
    must_not_run = _answering_agent(calls, "Regenerated answer", tmp_path)
    agents.append(must_not_run)
    before = _trace(tmp_path, task_id)
    _host_refused(post(), task_id)  # the unreconciled RUNNING row: nothing of this turn is live here any more
    assert _trace(tmp_path, task_id) == before
    _reconciled(tmp_path, monkeypatch, task_id, seed=False)
    before = _trace(tmp_path, task_id)
    for _second in (False, True):
        _host_refused(post(), task_id)
        assert agents == [must_not_run] and len(calls) == 1 and _trace(tmp_path, task_id) == before
        assert ctx.presence_turns.live() == [] and not any(ctx._inflight.values())
    assert is_reconciled_presence_placeholder(load_task_result(tmp_path, task_id))
    assert _prior_sends(tmp_path, task_id) == ((["Early part"] if prior_send == "delivered" else []),
                                               int(prior_send == "uncertain"))
    inbound = [row for row in _chat_rows(tmp_path) if row.get("direction") == "in" and row.get("task_id") == task_id]
    assert len(inbound) == 1  # the refusals never log the correspondent's message again
    # Fail-closed is per turn, and the refusals kept no capacity: another event of the room still runs.
    agents[:] = [_answering_agent(calls, "Fresh answer", tmp_path)]
    fresh = post("telegram:bot-1:43")
    assert fresh.status_code == 200 and fresh.json()["text"] == "Fresh answer" and agents == []
    assert "previous_attempt" not in calls[-1]["metadata"]["presence"]
    _host_refused(post(), task_id)


@pytest.mark.parametrize("status", [STATUS_RUNNING, STATUS_INTERRUPTED])
@pytest.mark.usefixtures("lone_host_world")  # its Host serves alone over tmp_path
def test_host_replays_the_late_canonical_terminal_of_a_refused_turn(tmp_path, status):
    """An older worker still finishing the turn writes its terminal after a refusal: the retry answers
    from that durable row, once, and never builds an agent."""
    agents: list = []
    _ctx, post, task_id = _host_post(tmp_path, agents)
    calls: list = []
    agents.append(_answering_agent(calls, "", tmp_path, lost=True))
    assert post().status_code == 500
    if status == STATUS_INTERRUPTED:
        write_task_result(tmp_path, task_id, STATUS_INTERRUPTED, result="Task interrupted.")
    must_not_run = _answering_agent(calls, "Regenerated answer", tmp_path)
    agents.append(must_not_run)
    _host_refused(post(), task_id)
    _complete(calls[0], "Late answer", tmp_path)  # the lost attempt's own terminal lands after all
    first = post()
    assert first.status_code == 200 and first.json()["text"] == "Late answer" and first.json()["turn_ref"] == task_id
    assert agents == [must_not_run] and len(calls) == 1
    assert _read_previous_turn(tmp_path, _event().conversation_key)["task_id"] == task_id  # repaired on replay
    replay = post()
    assert replay.status_code == 200 and replay.json() == first.json() and agents == [must_not_run]
    stored = load_task_result(tmp_path, task_id)
    assert stored["status"] == STATUS_COMPLETED and "superseded_placeholder" not in stored


@pytest.mark.usefixtures("lone_host_world")  # its Host serves alone over tmp_path
def test_host_retry_of_a_live_turn_joins_it_instead_of_refusing(tmp_path):
    """A RUNNING row whose execution is live in this Host is not a lost attempt: the retry joins it."""
    agents: list = []
    app, binding_id = _host(tmp_path, agents)
    ctx = app.state.host_service_context
    started, release, calls, joins = threading.Event(), threading.Event(), [], []

    def hold(_task):
        started.set()
        assert release.wait(60)

    agents.append(_answering_agent(calls, "Real answer", tmp_path, during=hold))
    turns = ctx.presence_turns
    start_or_dispatch, join = turns.start_or_dispatch, turns.join  # the Host dispatches to the lane carrier (1A)

    async def scenario():
        second_joined, loop = asyncio.Event(), asyncio.get_running_loop()

        def starting(turn_id, **kwargs):
            outcome = start_or_dispatch(turn_id, **kwargs)
            joins.append(outcome[1])
            return outcome

        def joining(turn_id, identity):
            if (execution := join(turn_id, identity)) is not None:
                joins.append(False)
                loop.call_soon_threadsafe(second_joined.set)
            return execution

        turns.start_or_dispatch, turns.join = starting, joining

        async def json_body():
            return _host_body(binding_id)

        def request():
            return SimpleNamespace(app=app, headers={"x-skill-token": "presence-token"}, json=json_body)

        first = asyncio.ensure_future(host_service._api_presence_turn(request()))
        assert await asyncio.to_thread(started.wait, 30)
        assert load_task_result(tmp_path, calls[0]["id"])["status"] == STATUS_RUNNING
        second = asyncio.ensure_future(host_service._api_presence_turn(request()))
        await asyncio.wait_for(second_joined.wait(), 30)
        release.set()
        return await asyncio.wait_for(asyncio.gather(first, second), 30)

    first, second = asyncio.run(scenario())
    assert joins == [True, False] and len(calls) == 1
    assert first.status_code == second.status_code == 200 and first.body == second.body
    assert json.loads(first.body)["text"] == "Real answer"


@pytest.mark.usefixtures("lone_host_world")  # its Host serves alone over tmp_path
def test_host_turn_that_never_started_runs_on_its_retry(tmp_path, monkeypatch):
    """No thread, or no agent before the running write: nothing of the turn ran, so the retry answers it."""
    agents: list = []
    ctx, post, task_id = _host_post(tmp_path, agents)
    start = threading.Thread.start

    def refuse_turn_threads(thread):
        if thread.name.startswith("inline_degraded-"):  # the degraded executor's carrier thread (2A)
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", refuse_turn_threads)
    refused = post()
    assert refused.status_code == 503 and (refused.json()["code"], refused.json()["disposition"]) == (
        "presence_turn_not_started", "retry")
    assert load_task_result(tmp_path, task_id) is None
    heard = _chat_rows(tmp_path)
    assert len(heard) == 1 and heard[0]["direction"] == "in"
    assert ctx.presence_turns.live() == [] and not any(ctx._inflight.values())
    monkeypatch.setattr(threading.Thread, "start", start)
    calls: list = []
    agents[:] = [RuntimeError("worker died before the running write"), _answering_agent(calls, "Real answer", tmp_path)]
    assert post().status_code == 500 and load_task_result(tmp_path, task_id) is None
    first = post()
    assert first.status_code == 200 and first.json()["text"] == "Real answer" and len(calls) == 1
    assert "previous_attempt" not in calls[0]["metadata"]["presence"]
    assert [row["direction"] for row in _chat_rows(tmp_path) if row.get("task_id") == task_id].count("in") == 1
    replay = post()
    assert replay.status_code == 200 and replay.json() == first.json() and len(calls) == 1


@pytest.mark.parametrize("swept", [False, True], ids=["before-the-sweep", "after-the-sweep"])
def test_a_turn_an_update_stopped_before_its_running_write_runs_on_its_retry(tmp_path, monkeypatch, lone_host_world, swept):
    """An update settles a turn that has written nothing yet: its row names no event and no executor. Whether the
    connector asks again before or after the orphan sweep, the turn never ran, so the retry answers it once; a retry
    that kept being refused stood first in its conversation for good."""
    from supervisor.worker_pool_lifecycle import _write_failure_result

    calls: list = []
    ctx, post, task_id = _host_post(tmp_path, [_answering_agent(calls, "Real answer", tmp_path)])
    assert _write_failure_result(task_id, reason="Task interrupted by an owner-requested managed update.",
                                 status=STATUS_INTERRUPTED) == STATUS_INTERRUPTED
    if swept:
        healed, _row = _sweep(tmp_path, monkeypatch, task_id, seed=False, boot="2027-01-15T07:59:00+00:00")
        assert healed == 1  # the real sweep, after the workers of the next server booted
    row = load_task_result(tmp_path, task_id)
    assert presence_turn_never_began(row) and row["status"] == (STATUS_FAILED if swept else STATUS_INTERRUPTED)
    first = post()
    assert first.status_code == 200, first.text
    assert first.json()["text"] == "Real answer" and len(calls) == 1
    stored = load_task_result(tmp_path, task_id)
    assert stored["status"] == STATUS_COMPLETED and stored["metadata"]["presence_event_identity"]
    replay = post()
    assert replay.json() == first.json() and len(calls) == 1
    assert ctx.presence_turns.live() == [] and not any(ctx._inflight.values())


@pytest.mark.parametrize("status,reason", [(STATUS_INTERRUPTED, None), (STATUS_FAILED, "task_done_lifecycle_fault")])
def test_the_stops_own_event_writes_no_failure_over_the_mark_a_resend_removed(tmp_path, lone_host_world, status, reason):
    """The stop writes its mark, then publishes task_done. A resend that removed the mark first leaves no row for that
    event, and none is written: a failure without its event would refuse every later resend. A turn that claims an end
    without any row still gets its fault."""
    from supervisor import events
    from tests._task_done_host import task_done_host

    calls: list = []
    _ctx, post, task_id = _host_post(tmp_path, [_answering_agent(calls, "Real answer", tmp_path)])
    events._handle_task_done({"type": "task_done", "task_id": task_id, "status": status, "task_type": "presence",
                              "ts": "2026-12-22T10:28:04+00:00"}, task_done_host(tmp_path, [], []))
    assert (load_task_result(tmp_path, task_id) or {}).get("reason_code") == reason
    if status == STATUS_INTERRUPTED:
        assert post().json()["text"] == "Real answer" and len(calls) == 1


@pytest.mark.parametrize("status,fields", [
    (STATUS_FAILED, {"reason_code": "budget_exhausted"}),  # a terminal of its own
    (STATUS_FAILED, {"reason_code": "interrupted_retry_lost", "status_reconciled_from": STATUS_INTERRUPTED,
                     "execution_owner": {"kind": "presence"}}),  # an executor took it: its RUNNING write landed
    pytest.param(STATUS_FAILED, {"reason_code": "worker_crash_retry_exhausted",
                                "status_reconciled_from": STATUS_RUNNING}, id="crashes-before-running-write"),
    pytest.param(STATUS_COMPLETED, {}, id="legacy-reply-without-identity"),
])
def test_a_row_without_its_event_that_may_have_run_is_never_started_again(tmp_path, lone_host_world, status, fields):
    calls: list = []
    _ctx, post, task_id = _host_post(tmp_path, [_answering_agent(calls, "Regenerated answer", tmp_path)])
    write_task_result(tmp_path, task_id, status, result="somebody's words", **fields)
    before = result_signature(tmp_path, task_id)
    refused = post()
    body = refused.json()
    assert (refused.status_code, body["code"], body["disposition"], body["turn_ref"]) == (
        409, "presence_event_identity_unproven", "rejected", task_id)
    assert body["ok"] is False and "outcome" not in body and not body.get("text")
    assert calls == [] and result_signature(tmp_path, task_id) == before


def _lost_v1_attempt(tmp_path, task_id, *, chat_id):
    """A v1 attempt that logged its inbound row, delivered one part through a tool, then died."""
    write_task_result(tmp_path, task_id, STATUS_RUNNING, result="Task is running.", ts="2026-05-28T00:00:00+00:00",
                      metadata={"source": "presence", "presence": {"binding_id": "1" * 32, "delivery_reporting_version": 1}})
    chat = tmp_path / "logs" / "chat.jsonl"
    append_jsonl(chat, {"direction": "in", "chat_id": chat_id, "client_message_id": "telegram:bot-1:42",
                        "text": "Hello", "task_id": task_id})
    append_jsonl(chat, {"type": "presence_delivery", "direction": "out", "chat_id": chat_id, "text": "Early part",
                        "task_id": task_id, "transport": {"conversation_key": _event().conversation_key, "delivery": {
                            "state": "delivered", "delivery_id": "send:early", "part_id": "0"}}})
    return chat


def _v1_kwargs(tmp_path, calls, reply="Real answer", **overrides):
    return dict(admission=_admission(), event=replace(_event(), delivery_reporting_version=1), repo_dir=tmp_path,
                drive_root=tmp_path, agent_factory=lambda **_kw: _answering_agent(calls, reply, tmp_path),
                gate=PresenceTurnGate(1), **overrides)


def _lose_attempt(tmp_path, monkeypatch, kind):
    """A real v1 attempt: inbound row, running write, one confirmed tool send, then its worker is lost.

    ``kind`` is how the lost row persists: still RUNNING, marked INTERRUPTED, or ``reopened`` — a
    placeholder an earlier release had already moved back to RUNNING for a re-run that was lost too.
    """
    calls: list = []

    def confirmed_send(task):
        dialogue_store.append(tmp_path, "chat", {
            "type": "presence_delivery", "direction": "out", "chat_id": task["chat_id"], "text": "Early part",
            "task_id": task["id"], "transport": {"conversation_key": _event().conversation_key, "delivery": {
                "state": "delivered", "delivery_id": "send:early", "part_id": "0"}}})

    with pytest.raises(RuntimeError, match="worker lost"):
        run_presence_turn(**{**_v1_kwargs(tmp_path, calls), "agent_factory": lambda **_kw: _answering_agent(
            calls, "", tmp_path, during=confirmed_send, lost=True)})
    task_id = calls[0]["id"]
    if kind == STATUS_INTERRUPTED:
        write_task_result(tmp_path, task_id, STATUS_INTERRUPTED, result="Task interrupted.")
    elif kind == "reopened":
        _reconciled(tmp_path, monkeypatch, task_id, seed=False)
        assert reopen_reconciled_presence_placeholder(tmp_path, task_id) is True
    assert load_task_result(tmp_path, task_id)["status"] == (STATUS_INTERRUPTED if kind == STATUS_INTERRUPTED
                                                             else STATUS_RUNNING)
    return calls[0]


@pytest.mark.parametrize("kind", [STATUS_RUNNING, STATUS_INTERRUPTED, "reopened"])
def test_stale_running_row_fails_closed_before_the_reconciler_runs(tmp_path, monkeypatch, kind):
    """An adapter retry inside the reconciler's grace window finds the dead attempt's row: formerly it re-ran
    with the confirmed send as context, now it is refused until the attempt's own terminal replays."""
    lost = _lose_attempt(tmp_path, monkeypatch, kind)
    task_id = lost["id"]
    assert _cached_result(tmp_path, task_id) is None and _prior_sends(tmp_path, task_id) == (["Early part"], 0)
    built: list = []
    kwargs = _retry_kwargs(tmp_path, built)
    _assert_fails_closed(tmp_path, task_id, kwargs, built)
    _complete(lost, "Late answer", tmp_path)  # a later canonical terminal
    first = run_presence_turn(**kwargs)
    assert (first.outcome, first.text, first.task_id) == ("message", "Late answer", task_id) and built == []
    assert run_presence_turn(**kwargs) == first and built == []
    stored = load_task_result(tmp_path, task_id)
    assert stored["status"] == STATUS_COMPLETED and stored["terminal_origin"] == "model_final"
    assert [row["direction"] for row in _chat_rows(tmp_path) if row.get("task_id") == task_id].count("in") == 1


def test_a_lost_attempt_blocks_only_its_own_event(tmp_path, monkeypatch):
    """Another event of the same conversation has no running row of its own: it runs as a fresh turn,
    and neither touches the lost row nor unblocks it."""
    lost = _lose_attempt(tmp_path, monkeypatch, STATUS_RUNNING)
    lost_row = result_signature(tmp_path, lost["id"])
    built: list = []
    fresh_kwargs = _retry_kwargs(tmp_path, built, reply="Fresh answer")
    fresh_kwargs["event"] = replace(fresh_kwargs["event"], source_event_id="telegram:bot-1:43")
    fresh = run_presence_turn(**fresh_kwargs)
    assert fresh.text == "Fresh answer" and fresh.task_id != lost["id"] and len(built) == 1
    assert result_signature(tmp_path, lost["id"]) == lost_row
    built.clear()
    _assert_fails_closed(tmp_path, lost["id"], _retry_kwargs(tmp_path, built), built)


@pytest.mark.parametrize("reconciled", [False, True])
def test_a_refused_retry_records_once_without_asking_owner_or_correspondent(tmp_path, monkeypatch, reconciled):
    """Retain one source-backed observation without sending an owner question or correspondent text."""
    from supervisor import message_bus

    lost = _lose_attempt(tmp_path, monkeypatch, STATUS_RUNNING)
    if reconciled:
        _reconciled(tmp_path, monkeypatch, lost["id"], seed=False)
    before, dialogue = load_task_result(tmp_path, lost["id"]), _trace(tmp_path, lost["id"])[2]
    notices: list = []
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: object())
    monkeypatch.setattr(message_bus, "send_with_budget", lambda *args, **kwargs: notices.append((args, kwargs)))
    built: list = []
    kwargs = _retry_kwargs(tmp_path, built)
    for _second in (False, True):
        _refused(kwargs)
        assert built == [] and notices == [] and _trace(tmp_path, lost["id"])[2] == dialogue
    after = load_task_result(tmp_path, lost["id"])
    assert _attempt_body(after) == _attempt_body(before)
    assert is_reconciled_presence_placeholder(after) is reconciled
    assert "presence_recovery_owner_notified" not in after
    assert len(_recovery_rows(tmp_path, lost["id"])) == 1

    class Quiet:
        def handle_task(self, task):
            write_task_result(tmp_path, task["id"], STATUS_COMPLETED, metadata=task["metadata"], result="")
            return [{"type": "presence_result", "outcome": "silent", "text": "", "work_ref": ""}]

    fresh = run_presence_turn(**{**kwargs, "event": replace(kwargs["event"], source_event_id="telegram:bot-1:43"),
                                 "agent_factory": lambda **_kw: Quiet()})
    assert fresh.outcome == "silent" and notices == []


def test_rotation_between_the_lost_attempt_and_its_retry_keeps_prior_sends_unknown(tmp_path):
    """Receipts in a rotated archive are not counted as zero, and a refused retry never re-logs the
    message into the live generation (formerly the re-run was told the count was unknown)."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    (tmp_path / "archive").mkdir()
    chat.rename(tmp_path / "archive" / "chat_20260528T000100.jsonl")  # the live generation rotated
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built), built)
    assert len(_recovery_rows(tmp_path, task_id)) == 1 and _prior_sends(tmp_path, task_id) == (None, 0)


def test_a_second_refusal_after_the_rotation_keeps_the_count_unknown(tmp_path):
    """No retry may leave a fresh inbound row a later reader mistakes for complete receipt coverage:
    formerly a second death proved it for the re-run; now neither refusal writes into the live file."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    (tmp_path / "archive").mkdir()
    chat.rename(tmp_path / "archive" / "chat_20260528T000100.jsonl")
    chat.touch()  # the rotator leaves a fresh live generation behind, as in production
    built: list = []
    kwargs = _retry_kwargs(tmp_path, built)
    for _attempt in ("A", "B"):
        _refused(kwargs)
        assert built == [] and _chat_rows(tmp_path) == _recovery_rows(tmp_path, task_id) and _prior_sends(tmp_path, task_id) == (None, 0)


def test_rejected_build_leaves_the_placeholder_and_the_next_retry_still_fails_closed(tmp_path, monkeypatch):
    """The host mark never moves aside. Formerly a rejected build kept it for the re-run that followed; now
    the lost attempt is refused before any build or staging, whatever files the retry carries."""
    task_id = _task_id(_admission(), _event())
    row = _reconciled(tmp_path, monkeypatch, task_id)
    built: list = []
    kwargs = _retry_kwargs(tmp_path, built, version=0)
    _refused({**kwargs, "staged_files": [tmp_path / "missing.png"]})
    assert _attempt_body(load_task_result(tmp_path, task_id)) == _attempt_body(row) and built == []  # still the placeholder
    _assert_fails_closed(tmp_path, task_id, kwargs, built)
    assert _attempt_body(load_task_result(tmp_path, task_id)) == _attempt_body(row)


def test_uncertain_receipts_fail_closed_and_stay_a_floor(tmp_path):
    """A timed-out send the provider never confirmed is neither counted nor forgotten — and it is exactly
    the effect a regenerated turn could duplicate, so the retry is refused (formerly it re-ran)."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    append_jsonl(chat, {"type": "presence_delivery", "direction": "system", "chat_id": 7, "text": "Maybe part",
                        "task_id": task_id, "transport": {"conversation_key": _event().conversation_key, "delivery": {
                            "state": "uncertain", "delivery_id": "send:late", "part_id": "0"}}})
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built), built)
    assert _prior_sends(tmp_path, task_id) == (["Early part"], 1)


@pytest.mark.parametrize("states, uncertain", [(("uncertain", "failed"), 0), (("failed", "uncertain"), 1)])
def test_a_part_settles_by_its_latest_receipt(tmp_path, states, uncertain):
    """A timed-out part the provider later refused is neither delivered nor possibly landed; a refused
    part whose retry timed out may have landed after all. Either way the lost turn is not regenerated."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    for state in states:
        append_jsonl(chat, {"type": "presence_delivery", "direction": "system", "chat_id": 7, "text": "Maybe part",
                            "task_id": task_id, "transport": {"conversation_key": _event().conversation_key, "delivery": {
                                "state": state, "delivery_id": "send:late", "part_id": "0"}}})
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built), built)
    assert _prior_sends(tmp_path, task_id) == (["Early part"], uncertain)


def test_an_attempt_that_died_before_its_running_write_still_logs_the_message_once(tmp_path):
    """Only the inbound row survives such a death; the retry must not repeat the correspondent."""
    calls: list = []
    kwargs = _v1_kwargs(tmp_path, calls)
    agents = [None, _answering_agent(calls, "Real answer", tmp_path)]

    def factory(**_kw):
        agent = agents.pop(0)
        if agent is None:
            raise RuntimeError("worker died before the running write")
        return agent

    with pytest.raises(RuntimeError):
        run_presence_turn(**{**kwargs, "agent_factory": factory})
    first = run_presence_turn(**{**kwargs, "agent_factory": factory})
    assert first.text == "Real answer" and "previous_attempt" not in calls[0]["metadata"]["presence"]
    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    assert [row["direction"] for row in rows if row.get("task_id") == first.task_id].count("in") == 1


def test_a_confirmed_part_later_refused_is_not_delivered(tmp_path):
    """One latest-state rule for confirmed and uncertain parts alike; zero confirmed sends is still no proof
    that the lost model/tool work had no effect, so the retry is refused (formerly it re-ran)."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    append_jsonl(chat, {"type": "presence_delivery", "direction": "system", "chat_id": 7, "text": "Early part",
                        "task_id": task_id, "transport": {"conversation_key": _event().conversation_key, "delivery": {
                            "state": "failed", "delivery_id": "send:early", "part_id": "0"}}})
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built), built)
    assert _prior_sends(tmp_path, task_id) == ([], 0)


def test_a_receipt_addressed_to_another_conversation_does_not_count(tmp_path):
    """A tool send elsewhere with the same body is not this conversation's delivery."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    append_jsonl(chat, {"type": "presence_delivery", "direction": "out", "chat_id": 8, "text": "Early part",
                        "task_id": task_id, "transport": {"conversation_key": "telegram:bot-1:other-room:0", "delivery": {
                            "state": "delivered", "delivery_id": "send:elsewhere", "part_id": "0"}}})
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built), built)
    assert _prior_sends(tmp_path, task_id) == (["Early part"], 0)


def test_reconciler_skips_a_row_whose_retry_went_live_after_the_decision(tmp_path, monkeypatch):
    """The orphan decision is taken outside the row lock; a presence retry that registered meanwhile
    cancels the write, and the same sweep heals once nothing is live."""
    from ouroboros import presence_runner, task_status

    task_id = "presence-raced"
    real_effective, order = task_status.effective_task_result, []

    def effective_then_retry_registers(root, tid, *args, **kwargs):
        effective = real_effective(root, tid, *args, **kwargs)
        if tid.get("task_id") == task_id and not order:  # the retry goes live right after the sweep decided
            order.append("live")
            with presence_runner._LIVE_LOCK:
                presence_runner._LIVE_PRESENCE_TASKS.add((str(tmp_path.resolve()), task_id))
        return effective

    monkeypatch.setattr(task_status, "effective_task_result", effective_then_retry_registers)
    try:
        healed, row = _sweep(tmp_path, monkeypatch, task_id)
        assert (healed, row["status"], order) == (0, STATUS_RUNNING, ["live"])  # decision dropped, row untouched
    finally:
        with presence_runner._LIVE_LOCK:
            presence_runner._LIVE_PRESENCE_TASKS.discard((str(tmp_path.resolve()), task_id))
    healed, row = _sweep(tmp_path, monkeypatch, task_id, seed=False)
    assert healed == 1 and row["status"] == STATUS_FAILED and row["status_reconciled_from"] == STATUS_RUNNING


def test_reconciler_settles_nothing_when_the_row_was_requeued_after_the_decision(tmp_path, monkeypatch):
    """A row requeued (scheduled) between the decision and the write is neither healed nor cleaned up."""
    from ouroboros import owner_quiz, task_status

    task_id = "presence-requeued"
    real_effective, cleanups = task_status.effective_task_result, []

    def effective_then_requeue(root, tid, *args, **kwargs):
        effective = real_effective(root, tid, *args, **kwargs)
        if tid.get("task_id") == task_id:
            write_task_result(tmp_path, task_id, "scheduled", result="New authority")
        return effective

    monkeypatch.setattr(task_status, "effective_task_result", effective_then_requeue)
    monkeypatch.setattr(owner_quiz, "reconcile_terminal", lambda root, tid: cleanups.append(tid))
    healed, row = _sweep(tmp_path, monkeypatch, task_id)
    assert (healed, row["status"], row["result"], cleanups) == (0, "scheduled", "New authority", [])
    # The same sweep over a genuine orphan still heals and still runs the terminal cleanup.
    monkeypatch.setattr(task_status, "effective_task_result", real_effective)
    healed, row = _sweep(tmp_path, monkeypatch, "presence-orphan")
    assert (healed, row["status"], cleanups) == (1, STATUS_FAILED, ["presence-orphan"])


def test_an_unwritable_inbound_row_fails_the_turn_before_the_model_runs(tmp_path, monkeypatch):
    """The no-re-log rule assumes the inbound row landed; a failed append is a failed turn, then a retry logs it."""
    calls: list = []
    kwargs = _v1_kwargs(tmp_path, calls)
    from ouroboros.store import StoreBusy

    real_append = dialogue_store.append  # the inbound row is a required write: a store failure raises

    def unwritable_inbound(root, stream, row, **kw):
        if stream == "chat" and row.get("direction") == "in":
            raise StoreBusy("held by another writer")
        return real_append(root, stream, row, **kw)

    monkeypatch.setattr(dialogue_store, "append", unwritable_inbound)
    with pytest.raises(PresenceTurnError) as raised:
        run_presence_turn(**kwargs)
    assert raised.value.code == "chat_log_unwritable" and calls == []
    assert load_task_result(tmp_path, _task_id(_admission(), kwargs["event"])) is None  # no lost attempt to inherit
    monkeypatch.setattr(dialogue_store, "append", real_append)
    first = run_presence_turn(**kwargs)
    rows = [r for r in _chat_rows(tmp_path) if r.get("task_id") == first.task_id]
    # The retry logged the inbound row once and spoke nothing itself; the root's free host-facts
    # row (a system row with empty text) is bookkeeping in the room's history, not speech.
    facts = [r for r in rows if r.get("summary_kind") == "host_task_facts"]
    assert first.text == "Real answer" and [r["direction"] for r in rows if r not in facts] == ["in"]
    assert rows[0]["source"] == "presence:telegram" and all(r["direction"] == "system" and r["text"] == "" for r in facts)


def _sending_agent(calls, reply, drive_root, *, part):
    """A real-pipeline agent whose turn records one delivered receipt for this conversation mid-turn."""
    def send(task):
        dialogue_store.append(drive_root, "chat", {
            "type": "presence_delivery", "direction": "out", "chat_id": task["chat_id"], "text": part,
            "task_id": task["id"], "transport": {"conversation_key": _event().conversation_key,
                                                 "delivery": {"state": "delivered", "delivery_id": f"send:{part}", "part_id": "0"}}})
    return _answering_agent(calls, reply, drive_root, during=send)


def test_a_refused_retry_after_a_rotation_claims_no_sends_of_its_own(tmp_path):
    """Formerly the re-run's own receipts in the fresh live generation became its pointer's confirmed sends.
    A refused retry sends nothing and names no turn: the conversation's pointer is never written."""
    task_id = _task_id(_admission(), _event())
    chat = _lost_v1_attempt(tmp_path, task_id, chat_id=7)
    (tmp_path / "archive").mkdir()
    chat.rename(tmp_path / "archive" / "chat_20260528T000100.jsonl")
    chat.touch()  # the rotator leaves a fresh live generation behind, as in production
    calls: list = []
    kwargs = {**_v1_kwargs(tmp_path, calls), "agent_factory": lambda **_kw: _sending_agent(
        calls, "Real answer", tmp_path, part="Retry part")}
    _refused(kwargs)
    assert calls == [] and _chat_rows(tmp_path) == _recovery_rows(tmp_path, task_id)
    assert _read_previous_turn(tmp_path, _event().conversation_key) is None and _prior_sends(tmp_path, task_id) == (None, 0)


def test_a_presence_placeholder_owes_no_terminal_projection_even_when_its_retry_is_refused(tmp_path, monkeypatch):
    """The target's terminal-projection sweep must not post the placeholder's failure into the room, and a
    refused retry originates no terminal of its own (formerly the re-run's completion did), even when a
    stale marker was inherited."""
    from ouroboros.terminal_projection import (
        SETTLEMENT_NONE,
        reconcile_terminal_projections,
        settle_terminal_projection,
    )
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(tmp_path)

    task_id = _task_id(_admission(), _event())
    _reconciled(tmp_path, monkeypatch, task_id)
    assert reconcile_terminal_projections(tmp_path) == 0  # nothing owed for a placeholder
    assert not [row for row in _chat_rows(tmp_path) if row.get("type") == "task_summary"]
    # An install on the previous release already recorded readiness for the placeholder (its chat append
    # failed): the direct settlement path, as startup recovery calls it, must not publish it either.
    write_task_result(tmp_path, task_id, STATUS_FAILED, canonical_terminal_projection_ready={
        "summary_id": f"task-terminal:{task_id}", "token": "stale", "attempt": {}, "task_done_ts": "2026-05-28T00:00:05+00:00",
        "chat_id": 7})
    assert settle_terminal_projection(tmp_path, task_id) == SETTLEMENT_NONE
    assert not [row for row in _chat_rows(tmp_path) if row.get("type") == "task_summary"]
    # An install that ran the sweep before this rule left a failed marker on the placeholder.
    write_task_result(tmp_path, task_id, STATUS_FAILED, canonical_terminal_projection={
        "summary_id": f"task-terminal:{task_id}", "summary_kind": "terminal_root_projection", "attempt": {}})
    built: list = []
    _assert_fails_closed(tmp_path, task_id, _retry_kwargs(tmp_path, built, version=0), built)
    stored = load_task_result(tmp_path, task_id)
    assert is_reconciled_presence_placeholder(stored) and "superseded_placeholder" not in stored
    assert {"canonical_terminal_projection", "canonical_terminal_projection_ready"} <= set(stored)  # not moved aside
    assert reconcile_terminal_projections(tmp_path) == 0
    assert [row for row in _chat_rows(tmp_path) if row.get("type") == "task_summary"] == _recovery_rows(tmp_path, task_id)
    # An ordinary orphaned root (no presence identity) still gets its failed terminal row.
    _sweep(tmp_path, monkeypatch, "plain-orphan", metadata={"source": "chat"})
    assert reconcile_terminal_projections(tmp_path) == 1
    assert [row["status"] for row in _chat_rows(tmp_path)
            if row.get("type") == "task_summary" and row.get("task_id") == "plain-orphan"] == ["failed"]


@pytest.fixture(autouse=True)
def _focus_admission_enabled(monkeypatch):
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setattr("ouroboros.presence_admission.focus_enabled", lambda _root: True)
    monkeypatch.setattr("ouroboros.presence_admission.focus_allowance", lambda _root: {"status": "available", "remaining_usd": 10})
