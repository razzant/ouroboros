from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from supervisor import evolution_lifecycle as lifecycle


def test_consciousness_model_defaults_to_main(monkeypatch):
    from ouroboros.config import get_consciousness_model

    monkeypatch.setenv("OUROBOROS_MODEL", "openai/gpt-5.5")
    monkeypatch.delenv("OUROBOROS_MODEL_CONSCIOUSNESS", raising=False)
    assert get_consciousness_model() == "openai/gpt-5.5"
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "anthropic/claude-opus-4.8")
    assert get_consciousness_model() == "anthropic/claude-opus-4.8"


def test_evolution_campaign_text_includes_objective(tmp_path, monkeypatch):
    from supervisor import queue
    from supervisor import state as supervisor_state

    supervisor_state.init(tmp_path)
    queue.init(tmp_path)
    queue.start_evolution_campaign("Improve scheduler observability", source="test")

    text = queue.build_evolution_task_text(3)

    assert "EVOLUTION CAMPAIGN" in text
    assert "Improve scheduler observability" in text
    assert "the normal commit review by the review panel (`commit_reviewed`)" in text
    assert "triad + scope" not in text


def test_evolution_campaign_pause_resume_preserves_history(tmp_path):
    from supervisor import queue, state

    state.init(tmp_path)
    state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    first = queue.start_evolution_campaign("Improve scheduler observability", source="test")
    live = state.load_state()
    live["evolution_mode_enabled"] = True
    state.save_state(live)
    transaction = lifecycle.begin_evolution_transaction("task1", cycle=1, campaign=first)
    lifecycle.update_evolution_campaign_after_task(
        "task1",
        cost_usd=0.5,
        outcome_axes={"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}},
        rounds=3,
        transaction=transaction,
    )
    queue.pause_evolution_campaign("pause")
    resumed = queue.start_evolution_campaign("", source="test")

    assert resumed["id"] == first["id"]
    assert resumed["cycles_done"] == 1
    assert resumed["history"][0]["task_id"] == "task1"
    # ABI-3 (fix-round-3): the history row producer stamps the honest cost
    # name — this row reaches /api/state (the legacy kwarg above is the
    # internal lifecycle API parameter, not a persisted key).
    assert resumed["history"][0]["accounted_upper_bound_usd"] == 0.5
    assert "cost_usd" not in resumed["history"][0]


def _owner_campaign(tmp_path, monkeypatch, **live_fields):
    """An owner-selected campaign over the real tick, admission and completion consumers
    (isolated drive; the pytest repo root has no Git, so cycle cleanup runs no Git command)."""
    from ouroboros import usage_store
    from supervisor import queue
    from supervisor import state as supervisor_state

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    pending: list = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    notices: list = []
    monkeypatch.setattr(queue, "send_with_budget", lambda _chat, text, **_kw: notices.append(text))
    queue.start_evolution_campaign("Improve", source="owner")
    supervisor_state.update_state(lambda live: live.update(
        evolution_mode_enabled=True, owner_chat_id=1, **live_fields))
    usage_store.migrate_from_journal(tmp_path)  # as at boot: display only observes a published ledger
    ctx = SimpleNamespace(
        RUNNING={}, WORKERS={}, DRIVE_ROOT=tmp_path, REPO_DIR=tmp_path,
        load_state=supervisor_state.load_state, save_state=supervisor_state.save_state,
        append_jsonl=supervisor_state.append_jsonl, persist_queue_snapshot=lambda reason="": None,
        bridge=SimpleNamespace(push_log=lambda event: None),
    )
    return pending, notices, ctx


def _settle(tmp_path, task_id, cost):
    """One real physical attempt in the usage ledger, settled at ``cost`` (a late charge may
    exceed its small reservation, as a real one can)."""
    from ouroboros import usage_accounting as ua

    reservation = ua.reserve_attempt(ua.AttemptRequest(  # no global_limit_usd: the live TOTAL_BUDGET, as admission
        model="openai/gpt-5.2", provider="openai", reservation_usd=0.01,
        drive_root=tmp_path, task_id=task_id, root_task_id=task_id, source="test"))
    ua.mark_dispatched(reservation)
    ua.settle_attempt(reservation, {"prompt_tokens": 5, "completion_tokens": 2}, cost_usd=cost, cost_final=True)


def _admit_and_finish_cycle(tmp_path, pending, ctx, outcome, *, cost=0.10):
    """One tick admits a cycle that makes one model call; its terminal goes through the real
    task_done consumer."""
    from ouroboros.task_results import STATUS_COMPLETED, STATUS_FAILED, write_task_result
    from supervisor import queue
    from supervisor.events import _handle_task_done

    queue.enqueue_evolution_task_if_needed()
    assert [row["type"] for row in pending] == ["evolution"]
    row = pending.pop()
    _settle(tmp_path, row["id"], cost)
    failed = outcome == "failed"
    status = STATUS_FAILED if failed else STATUS_COMPLETED
    write_task_result(tmp_path, row["id"], status, outcome_axes={
        "lifecycle": {"status": status}, "execution": {"status": "failed" if failed else "ok"},
        "objective": {"status": "not_evaluated", "source": "none"},
        "artifacts": {"status": "not_applicable"}, "review": {"status": "skipped"},
    })
    _handle_task_done({"type": "task_done", "task_id": row["id"], "task_type": "evolution", "status": status,
                       "metadata": {"evolution_transaction": row["metadata"]["evolution_transaction"]}}, ctx)
    return row


@pytest.mark.parametrize("outcome", ["failed", "completed_without_commit"])
def test_cycles_past_the_former_count_stops_keep_the_campaign_admitting(tmp_path, monkeypatch, outcome):
    """Owner decision 2026-11-02: neither three consecutive failures nor three unabsorbed
    cycles of one objective pause, disable or refuse a selected campaign. Both counts stay
    recorded as evidence by the completion consumer."""
    from ouroboros.evolution_fingerprint import canonical_objective_fingerprint
    from supervisor import queue
    from supervisor import state as supervisor_state

    pending, notices, ctx = _owner_campaign(tmp_path, monkeypatch)
    for _cycle in range(3):
        _admit_and_finish_cycle(tmp_path, pending, ctx, outcome)
    campaign = queue.get_evolution_status_snapshot()["campaign"]
    assert [tx["cycle_outcome"] for tx in campaign["transaction_history"]] == ["no_op"] * 3
    assert campaign["objective_repeat_counts"] == {canonical_objective_fingerprint("Improve"): 3}
    failures = int(supervisor_state.load_state().get("evolution_consecutive_failures") or 0)
    assert failures == (3 if outcome == "failed" else 0)

    queue.enqueue_evolution_task_if_needed()  # the fourth cycle crosses the former stop(s)

    assert [row["metadata"]["evolution_transaction"]["cycle"] for row in pending] == [4]
    snapshot = queue.get_evolution_status_snapshot()
    assert (snapshot["status"], snapshot["campaign"]["status"], snapshot["enabled"]) == ("queued", "active", True)
    assert snapshot["consecutive_failures"] == failures
    assert notices == []


def test_a_one_shot_campaign_still_ends_after_its_cycle(tmp_path, monkeypatch):
    from supervisor import queue
    from supervisor import state as supervisor_state

    pending, notices, ctx = _owner_campaign(tmp_path, monkeypatch, post_task_autostop=True)
    _admit_and_finish_cycle(tmp_path, pending, ctx, "completed_without_commit")
    live = supervisor_state.load_state()
    assert (live["evolution_mode_enabled"], live["post_task_autostop"]) == (False, False)

    queue.enqueue_evolution_task_if_needed()

    assert pending == [] and notices == []


def test_known_money_below_two_dollars_admits_and_only_exhaustion_refuses(tmp_path, monkeypatch):
    """Positive remaining money is ordinary money for Evolution; an exhausted limit refuses the
    next cycle without switching the owner's campaign off, and a raised limit admits again."""
    from supervisor import queue
    from supervisor import state as supervisor_state

    from tests._usage_store_testing import fresh_tariff_reads

    pending, notices, ctx = _owner_campaign(tmp_path, monkeypatch)
    monkeypatch.setenv("TOTAL_BUDGET", "5")  # the live limit the one question reads
    tariffs = fresh_tariff_reads(monkeypatch)  # no catalog answers Main's tariff: unknown, so paid
    _settle(tmp_path, "earlier-work", 3.50)
    assert supervisor_state.budget_remaining({}, strict=True) == pytest.approx(1.50)
    _admit_and_finish_cycle(tmp_path, pending, ctx, "completed_without_commit")  # costs $0.10

    _settle(tmp_path, "late-charge", 1.50)  # known spend now exceeds the $5 limit
    assert supervisor_state.budget_remaining({}, strict=True) <= 0
    queue.enqueue_evolution_task_if_needed()
    assert pending == []
    snapshot = queue.get_evolution_status_snapshot()
    assert (snapshot["status"], snapshot["campaign"]["status"], snapshot["enabled"]) == ("budget_blocked", "active", True)
    assert notices == []

    assert tariffs.settled() and all(thread == "pricing-warm" for _model, thread, _q in tariffs.reads)  # off the tick

    monkeypatch.setenv("TOTAL_BUDGET", "6")
    queue.enqueue_evolution_task_if_needed()
    assert [row["metadata"]["evolution_transaction"]["cycle"] for row in pending] == [2]


def test_evolution_enqueue_attaches_lightweight_transaction(tmp_path, monkeypatch):
    from supervisor import queue
    from supervisor import state as supervisor_state

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    monkeypatch.setattr(queue, "send_with_budget", lambda *args, **kwargs: None)
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    st["owner_chat_id"] = 1
    supervisor_state.save_state(st)

    queue.enqueue_evolution_task_if_needed()

    assert len(pending) == 1
    tx = pending[0]["metadata"]["evolution_transaction"]
    assert tx["transaction_id"]
    assert tx["task_id"] == pending[0]["id"]
    assert tx["base_head"] or tx["base_head"] == ""
    campaign = queue.get_evolution_status_snapshot()["campaign"]
    assert campaign["active_transaction"]["transaction_id"] == tx["transaction_id"]


def test_evolution_task_completion_preserves_live_transaction_updates(tmp_path):
    from supervisor import queue
    from supervisor import state as supervisor_state

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    campaign = queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    supervisor_state.save_state(st)
    stale = queue.begin_evolution_transaction("task1", cycle=1, campaign=campaign)
    assert lifecycle.record_evolution_commit(
        campaign["id"], stale["transaction_id"], "task1", "abc123",
    )["ok"] is True
    lifecycle.update_evolution_transaction(
        "task1",
        preflight_status="passed",
        triad_scope_status="passed",
        push_status="skipped_or_failed",
    )

    recorded = lifecycle.update_evolution_campaign_after_task(
        "task1",
        cost_usd=1.0,
        outcome_axes={"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}},
        rounds=3,
        transaction=stale,
    )
    campaign = queue.get_evolution_status_snapshot()["campaign"]

    assert recorded["accepted"] is True
    assert recorded["persisted"] is True
    assert recorded["transaction"]["commit_sha"] == "abc123"
    assert campaign["history"][0]["transaction"]["commit_sha"] == "abc123"
    assert campaign.get("transaction_history", []) == []
    assert campaign["active_transaction"]["commit_sha"] == "abc123"
    assert campaign["active_transaction"]["restart_required"] is True
    assert campaign["active_transaction"]["cycle_outcome"] == "waiting_for_restart"
    assert (tmp_path / "state" / "pending_restart_verify.json").is_file()
    assert int(campaign.get("absorbed_cycles_done") or 0) == 0
    replay_recorded = lifecycle.update_evolution_campaign_after_task(
        "task1",
        cost_usd=1.0,
        outcome_axes={"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}},
        rounds=3,
        transaction=stale,
    )
    campaign = queue.get_evolution_status_snapshot()["campaign"]
    assert replay_recorded["replay"] is True
    assert replay_recorded["transaction"]["commit_sha"] == "abc123"
    assert len(campaign["history"]) == 1
    assert campaign["cycles_done"] == 1

    lifecycle.complete_evolution_campaign("previous scenario complete", cleanup_worktree=False)
    campaign = queue.start_evolution_campaign("Improve", source="test")
    no_durability = queue.begin_evolution_transaction("task2", cycle=2, campaign=campaign)
    lifecycle.update_evolution_campaign_after_task(
        "task2",
        cost_usd=0.0,
        outcome_axes={"execution": {"status": "infra_failed"}, "objective": {"status": "not_evaluated"}},
        rounds=0,
        transaction=no_durability,
    )
    campaign = queue.get_evolution_status_snapshot()["campaign"]
    assert "active_transaction" not in campaign
    assert campaign["transaction_history"][-1]["task_id"] == "task2"
    assert campaign["transaction_history"][-1]["cycle_outcome"] == "no_op"


def test_terminal_evolution_event_without_running_metadata_updates_transaction(tmp_path):
    from supervisor import queue
    from supervisor import state as supervisor_state
    from supervisor.events import _handle_task_done
    from ouroboros.evolution_checkpoints import CHECKPOINTS_REL
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result
    from ouroboros.utils import iter_jsonl_objects

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    campaign = queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    supervisor_state.save_state(st)
    tx = queue.begin_evolution_transaction("task-cancel", cycle=1, campaign=campaign)
    write_task_result(tmp_path, "task-cancel", STATUS_CANCELLED, cost_usd=1.0, total_rounds=1)

    ctx = SimpleNamespace(
        RUNNING={},
        WORKERS={},
        DRIVE_ROOT=tmp_path,
        REPO_DIR=tmp_path,
        load_state=supervisor_state.load_state,
        save_state=supervisor_state.save_state,
        append_jsonl=supervisor_state.append_jsonl,
        persist_queue_snapshot=lambda reason="": None,
        bridge=SimpleNamespace(push_log=lambda event: None),
    )

    evt = {
        "type": "task_done",
        "task_id": "task-cancel",
        "task_type": "evolution",
        "result_status": "cancelled",
        "metadata": {"evolution_transaction": tx},
    }

    _handle_task_done(evt, ctx)
    _handle_task_done(evt, ctx)

    campaign = queue.get_evolution_status_snapshot()["campaign"]
    assert campaign["history"][0]["task_id"] == "task-cancel"
    assert campaign["history"][0]["transaction"]["transaction_id"] == tx["transaction_id"]
    assert "active_transaction" not in campaign
    assert campaign["transaction_history"][-1]["task_id"] == "task-cancel"
    assert campaign["transaction_history"][-1]["cycle_outcome"] == "no_op"
    assert len(campaign["history"]) == 1
    assert campaign["cycles_done"] == 1
    assert int(supervisor_state.load_state().get("evolution_consecutive_failures") or 0) == 1
    assert len(list(iter_jsonl_objects(tmp_path / CHECKPOINTS_REL))) == 1


def test_degraded_evolution_axes_count_as_failure(tmp_path):
    from supervisor import queue
    from supervisor import state as supervisor_state
    from supervisor.events import _handle_task_done
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    campaign = queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    supervisor_state.save_state(st)
    tx = queue.begin_evolution_transaction("task-degraded", cycle=1, campaign=campaign)
    write_task_result(
        tmp_path,
        "task-degraded",
        STATUS_COMPLETED,
        cost_usd=1.0,
        total_rounds=1,
        outcome_axes={
            "lifecycle": {"status": "completed"},
            "execution": {"status": "degraded", "reason_code": "verification_failed"},
            "objective": {"status": "not_evaluated", "source": "none"},
            "artifacts": {"status": "not_applicable"},
            "review": {"status": "skipped"},
        },
    )

    ctx = SimpleNamespace(
        RUNNING={},
        WORKERS={},
        DRIVE_ROOT=tmp_path,
        REPO_DIR=tmp_path,
        load_state=supervisor_state.load_state,
        save_state=supervisor_state.save_state,
        append_jsonl=supervisor_state.append_jsonl,
        persist_queue_snapshot=lambda reason="": None,
        bridge=SimpleNamespace(push_log=lambda event: None),
    )

    _handle_task_done(
        {
            "type": "task_done",
            "task_id": "task-degraded",
            "task_type": "evolution",
            "status": STATUS_COMPLETED,
            "metadata": {"evolution_transaction": tx},
        },
        ctx,
    )

    assert int(supervisor_state.load_state().get("evolution_consecutive_failures") or 0) == 1


def test_cron_schedule_enqueues_once_when_due(tmp_path, monkeypatch):
    from supervisor import queue, state

    state.init(tmp_path)
    state.save_state({"owner_chat_id": 1})
    queue.init(tmp_path)
    pending = []
    running = {}
    seq = {"value": 0}
    queue.init_queue_refs(pending, running, seq)
    queue.upsert_scheduled_task({
        "id": "hourly",
        "name": "Hourly",
        "enabled": True,
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "next_run_at": "2000-01-01T00:00:00+00:00",
        "task": {
            "type": "task",
            "text": "scheduled work",
            "expected_output": "Scheduled report",
            "constraints": "No web",
            "allowed_resources": {"web": "false"},
            "deadline_at": "2100-06-04T12:00:00Z",
            "metadata": {"resource_intent": {"kind": "system_repo"}},
            "task_contract": {"success_criteria": ["report delivered"]},
        },
    })

    queue.check_scheduled_tasks()
    queue.check_scheduled_tasks()

    assert len(pending) == 1
    assert pending[0]["text"] == "scheduled work"
    assert pending[0]["type"] == "task"
    assert pending[0]["root_task_id"] == pending[0]["id"]
    assert pending[0]["actor_id"] == "scheduler"
    assert pending[0]["delegation_role"] == "root"
    assert pending[0]["expected_output"] == "Scheduled report"
    assert pending[0]["constraints"] == "No web"
    assert pending[0]["allowed_resources"] == {"web": False}
    assert pending[0]["deadline_at"] == "2100-06-04T12:00:00Z"
    # (W2) success_criteria is an input ALIAS: it arrives normalized into
    # acceptance_claims (one concept, one carrier), not double-persisted.
    contract = pending[0]["task_contract"]
    assert [c["claim"] for c in contract["acceptance_claims"]] == ["report delivered"]
    assert contract["success_criteria"] == []
    assert pending[0]["metadata"]["schedule_id"] == "hourly"


def test_cron_schedule_admission_refusal_waits_without_a_phantom_root(tmp_path, monkeypatch):
    """#1315: a refused cron occurrence WAITS on its row with the typed reason: no
    failed root, no failure_count, the same occurrence kept for the retry."""
    from ouroboros.task_results import load_task_result
    from supervisor import queue, state

    state.init(tmp_path)
    state.save_state({"owner_chat_id": 1})
    queue.init(tmp_path)
    queue.init_queue_refs([], {}, {"value": 0})
    queue.upsert_scheduled_task({
        "id": "blocked-cron",
        "name": "Blocked cron",
        "enabled": True,
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "next_run_at": "2000-01-01T00:00:00+00:00",
        "task": {"type": "task", "text": "must not become a phantom",
                 "metadata": {"resource_intent": {"kind": "system_repo"}}},
    })
    admitted_ids = []

    def _blocked(task, front=False, **_kw):
        admitted_ids.append(task["id"])
        return {**task, "_admission_blocked": "project_routing_fence"}

    monkeypatch.setattr(queue, "enqueue_task", _blocked)
    queue.check_scheduled_tasks()

    assert len(admitted_ids) == 1
    assert load_task_result(tmp_path, admitted_ids[0]) is None
    schedule = queue.list_scheduled_tasks()["tasks"][0]
    assert not schedule.get("failure_count")
    assert schedule["hold"]["reason"] == "project_routing_fence"
    assert schedule["occurrence"]["task_id"] == admitted_ids[0]
    assert schedule["next_run_at"] == "2000-01-01T00:00:00+00:00"  # no catch-up bookkeeping while waiting


def test_scheduled_task_without_owner_chat_waits_without_phantom_then_admits(tmp_path, monkeypatch):
    from supervisor import queue
    from supervisor import state as supervisor_state
    from ouroboros.task_results import load_task_result

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({"owner_chat_id": None})
    monkeypatch.setattr("ouroboros.config.get_bg_wakeup_min_sec", lambda: 0)
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    queue.upsert_scheduled_task({
        "id": "headless",
        "name": "Headless",
        "enabled": True,
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "next_run_at": "2000-01-01T00:00:00+00:00",
        "task": {"type": "task", "text": "scheduled work",
                 "metadata": {"resource_intent": {"kind": "explicit_none"}}},
    })

    queue.check_scheduled_tasks()

    waiting = queue.list_scheduled_tasks()["tasks"][0]
    assert pending == [] and waiting["hold"]["reason"] == "owner_chat_unknown"
    assert not waiting.get("failure_count")
    assert load_task_result(tmp_path, waiting["occurrence"]["task_id"]) is None
    supervisor_state.update_state(lambda st: st.update(owner_chat_id=1), confirm=("owner_chat_id",))
    queue.check_scheduled_tasks()
    assert len(pending) == 1 and pending[0]["chat_id"] == 1
    assert load_task_result(tmp_path, pending[0]["id"])["status"] == "scheduled"


def test_schedules_api_validates_five_field_cron(tmp_path):
    from ouroboros.gateway.schedules import api_schedules_delete, api_schedules_list, api_schedules_upsert
    from supervisor import queue

    queue.init(tmp_path)
    app = Starlette(routes=[
        Route("/api/schedules", endpoint=api_schedules_list, methods=["GET"]),
        Route("/api/schedules", endpoint=api_schedules_upsert, methods=["POST"]),
        Route("/api/schedules/{schedule_id}", endpoint=api_schedules_delete, methods=["DELETE"]),
    ])
    app.state.drive_root = tmp_path
    client = TestClient(app)

    bad = client.post("/api/schedules", json={"name": "bad", "trigger": {"type": "cron", "expr": "* * * *"}})
    assert bad.status_code == 400
    bad_semantic = client.post("/api/schedules", json={"name": "bad-semantic", "trigger": {"type": "cron", "expr": "61 * * * *"}})
    assert bad_semantic.status_code == 400
    good = client.post("/api/schedules", json={"id": "ok", "name": "ok", "trigger": {"type": "cron", "expr": "* * * * *"}})
    assert good.status_code == 200
    assert client.get("/api/schedules").json()["tasks"][0]["name"] == "ok"
    disabled = client.post("/api/schedules", json={"name": "bad-bool", "enabled": "false", "trigger": {"type": "cron", "expr": "* * * * *"}})
    assert disabled.status_code == 400
    workspace = client.post("/api/schedules", json={
        "name": "bad-workspace",
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "task": {"workspace_root": "/tmp/project", "text": "nope"},
    })
    assert workspace.status_code == 400
    nested_reserved = client.post("/api/schedules", json={
        "name": "bad-metadata",
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "task": {"text": "nope", "metadata": {"delegation_role": "subagent"}},
    })
    assert nested_reserved.status_code == 400
    nested_actor = client.post("/api/schedules", json={
        "name": "bad-actor",
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "task": {"text": "nope", "metadata": {"actor_id": "forged"}},
    })
    assert nested_actor.status_code == 400
    bad_metadata_type = client.post("/api/schedules", json={
        "name": "bad-metadata-type",
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "task": {"text": "nope", "metadata": "forged"},
    })
    assert bad_metadata_type.status_code == 400
    internal_type = client.post("/api/schedules", json={
        "name": "bad-type",
        "trigger": {"type": "cron", "expr": "* * * * *"},
        "task": {"type": "evolution", "text": "nope"},
    })
    assert internal_type.status_code == 400
    bad_id = client.post("/api/schedules", json={
        "id": "bad/id",
        "name": "bad-id",
        "trigger": {"type": "cron", "expr": "* * * * *"},
    })
    assert bad_id.status_code == 400
    deleted = client.delete("/api/schedules/ok").json()
    assert deleted["ok"] is True and deleted["status"] == "withdrawn"
    [withdrawn] = client.get("/api/schedules").json()["tasks"]
    assert withdrawn["id"] == "ok" and not withdrawn["enabled"]
    assert withdrawn["status"] == "delete_pending" and withdrawn["withdrawal"]["restorable"]


def test_skill_manifest_parses_scheduled_tasks():
    from ouroboros.contracts.skill_manifest import parse_skill_manifest_text

    manifest = parse_skill_manifest_text("""---
name: cron-demo
description: Cron demo
version: 0.1.0
type: extension
entry: plugin.py
permissions: [supervised_task]
scheduled_tasks:
  - name: refresh
    cron: "0 * * * *"
    timezone: Europe/Moscow
---
body
""")

    assert manifest.scheduled_tasks[0]["name"] == "refresh"
    assert manifest.validate() == []


def test_skill_manifest_rejects_invalid_scheduled_task_cron():
    from ouroboros.contracts.skill_manifest import SkillManifestError, parse_skill_manifest_text
    import pytest

    with pytest.raises(SkillManifestError):
        parse_skill_manifest_text("""---
name: cron-demo
description: Cron demo
version: 0.1.0
type: extension
entry: plugin.py
permissions: [supervised_task]
scheduled_tasks:
  - name: refresh
    cron: "61 * * * *"
---
body
""")


def test_skill_manifest_rejects_unsafe_scheduled_task_name():
    from ouroboros.contracts.skill_manifest import SkillManifestError, parse_skill_manifest_text
    import pytest

    with pytest.raises(SkillManifestError):
        parse_skill_manifest_text("""---
name: cron-demo
description: Cron demo
version: 0.1.0
type: extension
entry: plugin.py
permissions: [supervised_task]
scheduled_tasks:
  - name: "bad`name"
    cron: "0 * * * *"
---
body
""")


def test_schedule_slug_avoids_long_name_collisions():
    from ouroboros.schedule_contract import schedule_slug

    a = schedule_slug("skill", "x" * 100, "a")
    b = schedule_slug("skill", "x" * 100, "b")
    assert a != b
    assert len(a) <= 81


def test_frontend_evolution_and_consciousness_controls_are_present():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    evolution = (root / "web" / "modules" / "evolution.js").read_text(encoding="utf-8")
    settings_ui = (root / "web" / "modules" / "settings_ui.js").read_text(encoding="utf-8")
    settings = (root / "web" / "modules" / "settings.js").read_text(encoding="utf-8")

    assert "evo-start" in evolution
    assert "evo-stop" in evolution
    assert "/evolve on" in evolution
    assert "/evolve off" in evolution
    # Start is hard-disabled in light mode (self-modification gate); the behaviour, across
    # an in-flight command too, is pinned by web/tests/evolution_commands.test.js.
    assert "runtime.runtime_mode" in evolution
    from ouroboros.settings_setup_contract import build_setup_contract
    consciousness = next(row for row in build_setup_contract()["modelSlots"] if row["slot"] == "consciousness")
    assert consciousness["settingKey"] == "OUROBOROS_MODEL_CONSCIOUSNESS"
    assert consciousness["settingsToggleId"] == "s-local-consciousness"
    # Settings › Models draws that slot's page with the shared role editor (settings_models.js mountRole).
    assert "modelRolesHost(hostId)" in (root / "web" / "modules" / "settings_models.js").read_text(encoding="utf-8")
    # The role effort keys are retired: evolution and wakes start at the top of the owner's
    # effort range, which only the composer's Effort control shows and edits.
    assert "OUROBOROS_EFFORT_CONSCIOUSNESS" not in settings and "OUROBOROS_EFFORT_EVOLUTION" not in settings
    assert "data-effort-range-summary" not in settings_ui and "Reasoning Effort" not in settings_ui


def test_evolution_checkpoint_records_and_reads(tmp_path):
    from ouroboros.evolution_checkpoints import CHECKPOINTS_REL, append_evolution_checkpoint
    from ouroboros.utils import iter_jsonl_objects

    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "identity.md").write_text("id", encoding="utf-8")

    append_evolution_checkpoint(
        tmp_path,
        repo,
        task_id="evo1",
        campaign={"id": "camp", "objective": "Improve"},
        outcome_axes={"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}},
        cost_usd=1.25,
        rounds=3,
        transaction={"transaction_id": "tx1", "commit_sha": "abc"},
    )

    rows = list(iter_jsonl_objects(tmp_path / CHECKPOINTS_REL))
    assert rows[0]["task_id"] == "evo1"
    assert rows[0]["campaign_id"] == "camp"
    assert rows[0]["rounds"] == 3
    assert rows[0]["transaction"]["transaction_id"] == "tx1"


def test_solve_capability_digest_joins_taskdone_and_resolution_rows(tmp_path):
    """Block 5C: the digest joins task-done checkpoints with later cycle_outcome
    tags (last wins per task) and renders absorbed vs failed objective history."""
    from ouroboros.evolution_checkpoints import (
        append_cycle_outcome_checkpoint,
        append_evolution_checkpoint,
        build_solve_capability_digest,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "memory").mkdir()

    assert build_solve_capability_digest(tmp_path) == ""  # no history yet

    # Cycle 1: committed, recorded waiting_for_restart at task-done, absorbed at boot.
    append_evolution_checkpoint(
        tmp_path, repo, task_id="evo1",
        campaign={"id": "c1", "objective": "Harden the review loop"},
        outcome_axes={"execution": {"status": "ok"}}, cost_usd=2.5, rounds=12,
        transaction={"transaction_id": "tx1", "commit_sha": "abc123def456", "cycle_outcome": "waiting_for_restart"},
    )
    append_cycle_outcome_checkpoint(
        tmp_path,
        campaign={"id": "c1", "objective": "Harden the review loop"},
        transaction={"task_id": "evo1", "transaction_id": "tx1", "commit_sha": "abc123def456", "cycle_outcome": "absorbed"},
        source="boot_reconcile",
    )
    # Cycle 2: honest no-op at task-done.
    append_evolution_checkpoint(
        tmp_path, repo, task_id="evo2",
        campaign={"id": "c1", "objective": "Vague mega-refactor"},
        outcome_axes={"execution": {"status": "ok"}}, cost_usd=0.5, rounds=4,
        transaction={"transaction_id": "tx2", "commit_sha": "", "cycle_outcome": "no_op"},
    )

    digest = build_solve_capability_digest(tmp_path)
    assert "absorbed=1" in digest and "no_op=1" in digest
    assert "ABSORBED: Harden the review loop" in digest
    assert "abc123def4" in digest  # commit sha shortened
    assert "NO_OP: Vague mega-refactor" in digest

    # Long objectives carry an explicit truncation marker (no silent [:N]).
    append_evolution_checkpoint(
        tmp_path, repo, task_id="evo3",
        campaign={"id": "c1", "objective": "X" * 300},
        outcome_axes={"execution": {"status": "ok"}}, cost_usd=0.1, rounds=1,
        transaction={"transaction_id": "tx3", "commit_sha": "", "cycle_outcome": "no_op"},
    )
    assert "…[truncated; full objective in the ledger]" in build_solve_capability_digest(tmp_path)


def _make_git_repo(repo):
    import subprocess

    def _git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
            cwd=str(repo), check=True, capture_output=True, text=True,
        )
    repo.mkdir(parents=True, exist_ok=True)
    _git("init", "-b", "ouroboros")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "base")
    return _git


def test_no_op_cycle_resets_dirty_worktree_to_base_with_recovery_refs(tmp_path, monkeypatch):
    """Block 5D2: a no_op cycle deterministically restores the worktree to the
    transaction's base_head — dirty files stashed, ahead-HEAD preserved as a
    local branch, both recorded on the transaction (P1: no silent loss)."""
    import subprocess

    from supervisor import git_ops, queue
    from supervisor import state as supervisor_state

    repo = tmp_path / "repo"
    _git = _make_git_repo(repo)
    base_head = _git("rev-parse", "HEAD").stdout.strip()

    # Simulate cycle leftovers: an unreviewed local commit + dirty/untracked files.
    (repo / "wip.txt").write_text("unreviewed\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "unreviewed leftover")
    (repo / "dirty.txt").write_text("dirty\n", encoding="utf-8")

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})
    git_ops.init(repo, tmp_path, "")
    queue.init(tmp_path)
    queue.RUNNING.clear()

    campaign = queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    supervisor_state.save_state(st)
    tx = queue.begin_evolution_transaction("task-noop", cycle=1, campaign=campaign)
    assert tx["base_head"]  # begin records the CURRENT head (after leftover commit)
    # Rewrite base to the true cycle base for the scenario.
    lifecycle.update_evolution_transaction("task-noop", base_head=base_head)

    recorded = lifecycle.update_evolution_campaign_after_task(
        "task-noop", cost_usd=0.1,
        outcome_axes={"execution": {"status": "ok"}}, rounds=2,
        transaction=tx,
    )

    recorded_tx = recorded["transaction"]
    assert recorded_tx["cycle_outcome"] == "no_op"
    assert recorded_tx["cleanup_status"] == "reset_to_base"
    assert recorded_tx["cleanup_stash"].startswith("evolution-cycle-cleanup-")
    assert recorded_tx["cleanup_preserved_ref"].startswith("evolution-leftover-")
    # Worktree is back at base and clean.
    head_now = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True).stdout.strip()
    status_now = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo), capture_output=True, text=True).stdout.strip()
    assert head_now == base_head
    assert status_now == ""
    # Recovery refs exist: preserved branch points at the leftover commit; stash kept the dirty file.
    branches = subprocess.run(["git", "branch", "--list", "evolution-leftover-*"], cwd=str(repo), capture_output=True, text=True).stdout
    assert "evolution-leftover-" in branches
    stashes = subprocess.run(["git", "stash", "list"], cwd=str(repo), capture_output=True, text=True).stdout
    assert "evolution-cycle-cleanup-" in stashes


def test_no_op_cleanup_skips_when_other_tasks_running_or_already_clean(tmp_path):
    """Block 5D2 gates: concurrent tasks in the shared worktree block the reset;
    a clean at-base tree is a recorded no-op."""
    from supervisor import git_ops, queue

    repo = tmp_path / "repo"
    _make_git_repo(repo)
    git_ops.init(repo, tmp_path, "")
    queue.init(tmp_path)

    # Other task running → skip.
    queue.RUNNING.clear()
    queue.RUNNING["other-task"] = {"task": {"id": "other-task"}}
    tx1 = {"transaction_id": "t1", "base_head": "0" * 40}
    lifecycle._cleanup_worktree_after_cycle(tx1, "task-a")
    assert tx1["cleanup_status"] == "skipped_other_tasks_running"
    queue.RUNNING.clear()

    # Clean tree at base → already_clean, nothing destroyed.
    head = git_ops.git_capture(["git", "rev-parse", "HEAD"])[1].strip()
    tx2 = {"transaction_id": "t2", "base_head": head}
    lifecycle._cleanup_worktree_after_cycle(tx2, "task-b")
    assert tx2["cleanup_status"] == "already_clean"

    # No recorded base → skip.
    tx3 = {"transaction_id": "t3"}
    lifecycle._cleanup_worktree_after_cycle(tx3, "task-c")
    assert tx3["cleanup_status"] == "skipped_no_base"


def _only_cleanup_reads(cmd):
    """Behind a fence or a busy lock the cleanup reads this transaction's own label and branch and runs nothing else."""
    assert cmd[1] in {"for-each-ref", "log"}, f"evolution cleanup must not run {cmd} behind the guard"
    return 0, "", ""


def test_evolution_cleanup_never_mutates_checkout_owned_by_update(monkeypatch):
    from supervisor import git_ops, update_merge, workers

    lock = object()
    released = []
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda: lock)
    monkeypatch.setattr(update_merge, "release_update_lock", released.append)
    monkeypatch.setattr(
        workers, "repo_writer_admission_closed", lambda: "managed_update:smart"
    )
    monkeypatch.setattr(git_ops, "git_capture", _only_cleanup_reads)
    tx = {"base_head": "a" * 40, "transaction_id": "evo-update-race"}

    lifecycle._cleanup_worktree_after_cycle(tx, "evolution-task")

    assert tx["cleanup_status"] == "skipped_repo_writer_admission_closed"
    assert tx["cleanup_deferred_reason"] == "managed_update:smart"
    assert released == [lock]


def test_evolution_cleanup_skips_when_update_lock_is_busy(monkeypatch):
    from supervisor import git_ops, update_merge

    monkeypatch.setattr(
        update_merge,
        "acquire_update_lock",
        lambda: (_ for _ in ()).throw(RuntimeError("busy")),
    )
    monkeypatch.setattr(git_ops, "git_capture", _only_cleanup_reads)
    tx = {"base_head": "a" * 40, "transaction_id": "evo-update-lock-race"}

    lifecycle._cleanup_worktree_after_cycle(tx, "evolution-task")

    assert tx["cleanup_status"] == "skipped_managed_update_lock_busy"


def test_evolution_restart_uses_local_commit_not_origin_and_blocks_dirty_tree(tmp_path):
    from ouroboros.tools.control import _request_restart
    from ouroboros.tools.registry import ToolContext
    from supervisor import evolution_lifecycle, queue
    from supervisor import state as supervisor_state

    repo = tmp_path / "repo"
    repo.mkdir()
    _git = lambda *args: __import__("subprocess").run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)
    _git("init")
    _git("checkout", "-b", "ouroboros")
    (repo / "file.txt").write_text("ok\n", encoding="utf-8")
    _git("add", ".")
    __import__("subprocess").run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    )
    head = __import__("subprocess").run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
    ).stdout.strip()
    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    campaign = evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    supervisor_state.save_state(st)
    tx = evolution_lifecycle.begin_evolution_transaction("evo", cycle=1, campaign=campaign)
    assert evolution_lifecycle.record_evolution_commit(
        campaign["id"], tx["transaction_id"], "evo", head,
    )["ok"] is True
    ctx = ToolContext(
        repo_dir=repo,
        drive_root=tmp_path,
        current_task_type="evolution",
        task_id="evo",
        task_metadata={"evolution_transaction": tx},
    )
    ctx.last_reviewed_commit_sha = head

    result = _request_restart(ctx, "   ")

    assert result.startswith("RESTART_UNCONFIRMED:"), "the diagnostic marker is not a supervisor ACK"
    # Defect 4 of #6659: the tool names the expected LOCAL commit and its claim on the request;
    # the verify record is written only when the supervisor accepts, never by the tool.
    intent = ctx.pending_events[-1]
    assert intent["phase"] == "intent" and intent["reason"] == "agent_requested_restart"
    assert intent["expected_sha"] == head
    assert intent["evolution_claim"]["transaction_id"] == tx["transaction_id"]
    assert not (tmp_path / "state" / "pending_restart_verify.json").exists()
    assert ctx.pending_restart_is_evolution is True
    (repo / "file.txt").write_text("dirty\n", encoding="utf-8")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path, current_task_type="evolution")

    result = _request_restart(ctx, "dirty")

    assert "RESTART_BLOCKED" in result
    assert "exact local commit receipt" in result


def test_toggle_evolution_tool_accepts_objective(tmp_path, monkeypatch):
    from ouroboros.tools.control import _toggle_evolution

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    pending = []
    result = _toggle_evolution(SimpleNamespace(pending_events=pending), True, objective="Improve cron")

    assert "ON" in result
    assert pending[0]["objective"] == "Improve cron"


def test_toggle_evolution_tool_refuses_in_light_mode(monkeypatch):
    from ouroboros.tools.control import _toggle_evolution

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    pending = []
    result = _toggle_evolution(SimpleNamespace(pending_events=pending), True)

    # The tool's own result reflects the block; no event is queued.
    assert "light" in result.lower()
    assert pending == []


def test_memory_provenance_records_old_and_new_content(tmp_path):
    from ouroboros.tools.control import _update_identity
    from ouroboros.tools.knowledge import _knowledge_write
    from ouroboros.tools.registry import ToolContext
    from ouroboros.knowledge import read_knowledge_note, resolve_knowledge_address

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    _knowledge_write(ctx, "facts", "old", mode="overwrite")
    current = read_knowledge_note(resolve_knowledge_address(tmp_path, "facts"))
    _knowledge_write(ctx, "facts", "new", mode="overwrite", expected_revision=current.revision)
    history = [
        json.loads(line)
        for line in (tmp_path / "memory" / "knowledge_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    from tests._knowledge_history_shared import published, replaced
    assert replaced(tmp_path, history[-1]) == current.text
    assert published(tmp_path, history[-1]) == "---\ntype: note\n---\nnew"

    from hashlib import sha256
    from ouroboros.memory import Memory
    Memory(tmp_path).ensure_files()
    identity = tmp_path / "memory/identity.md"
    # No length floor: a short identity is written and journaled like any other (owner 12.11, 2A).
    assert _update_identity(ctx, "I am v1.", sha256(identity.read_bytes()).hexdigest()).startswith("OK:")
    assert _update_identity(ctx, "I am v2.", sha256(identity.read_bytes()).hexdigest()).startswith("OK:")
    identity_history = [
        json.loads(line)
        for line in (tmp_path / "memory" / "identity_journal.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert identity_history[-1]["old_content"].startswith("I am v1")
    assert identity_history[-1]["new_content"].startswith("I am v2")


def test_evolution_block_reason_depends_on_runtime_mode(monkeypatch):
    from supervisor import queue

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    blocked = queue.evolution_block_reason()
    assert blocked
    assert "need Access above Light" in blocked  # the setting by the name its row has

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    assert queue.evolution_block_reason() == ""
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    assert queue.evolution_block_reason() == ""


def test_enqueue_evolution_blocked_in_light_mode(tmp_path, monkeypatch):
    from supervisor import queue
    from supervisor import state as supervisor_state

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    sent = []
    monkeypatch.setattr(queue, "send_with_budget", lambda chat_id, text, *a, **k: sent.append(text))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    st["owner_chat_id"] = 1
    supervisor_state.save_state(st)

    queue.enqueue_evolution_task_if_needed()

    assert pending == []
    assert supervisor_state.load_state()["evolution_mode_enabled"] is False
    campaign = queue.get_evolution_status_snapshot()["campaign"]
    assert (campaign["status"], campaign["pause_reason"]) == ("paused", "access_light")
    assert any("light" in m.lower() for m in sent)


def test_enqueue_evolution_omits_duplicate_cycle_message(tmp_path, monkeypatch):
    from supervisor import queue
    from supervisor import state as supervisor_state

    supervisor_state.init(tmp_path)
    supervisor_state.save_state({})  # an initialized install (#1307)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    sent = []
    monkeypatch.setattr(queue, "send_with_budget", lambda chat_id, text, *a, **k: sent.append(text))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    queue.start_evolution_campaign("Improve", source="test")
    st = supervisor_state.load_state()
    st["evolution_mode_enabled"] = True
    st["owner_chat_id"] = 1
    st["spent_usd"] = 0.0
    supervisor_state.save_state(st)

    queue.enqueue_evolution_task_if_needed()

    assert len(pending) == 1
    assert pending[0]["type"] == "evolution"
    # The task's own card is its start (no standalone bubble); the redundant
    # "Evolution #N: <id>" enqueue bubble is gone.
    assert not any("Evolution #" in m for m in sent)


def test_runtime_context_includes_schedule_digest(tmp_path):
    from ouroboros.context import build_runtime_section

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "scheduled_tasks.json").write_text(json.dumps({
        "tasks": [{
            "id": "hourly", "name": "Hourly", "enabled": True,
            "trigger": {"type": "cron", "expr": "0 * * * *"},
            "timezone": "Europe/Moscow", "next_run_at": "2030-01-01T00:00:00+00:00",
        }]
    }), encoding="utf-8")
    env = SimpleNamespace(
        repo_dir=tmp_path, drive_root=tmp_path,
        drive_path=lambda rel: tmp_path / rel,
    )

    section = build_runtime_section(env, {"id": "t1", "type": "task"})

    assert "scheduled_tasks" in section
    assert "hourly" in section
    assert "0 * * * *" in section


@pytest.mark.parametrize("command", ["status", "watch"])
def test_cli_evolve_reads_the_whole_campaign_from_compact_state(monkeypatch, capsys, command):
    from ouroboros import cli

    evolution = {"enabled": True, "campaign": {"history": [{"cycle": 3}]}}
    reads = []

    def request(method, path):
        reads.append((method, path))
        return {"evolution_state": evolution}

    def interrupt(_interval):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_client", lambda args: SimpleNamespace(request=request))
    monkeypatch.setattr(cli, "time", SimpleNamespace(sleep=interrupt))
    assert cli.main(["evolve", command]) == (130 if command == "watch" else 0)
    assert reads == [("GET", "/api/state?view=compact")]
    assert json.loads(capsys.readouterr().out) == evolution


def test_cli_evolve_start_refused_in_light_mode(monkeypatch):
    from ouroboros import cli

    class FakeClient:
        def __init__(self):
            self.posts = []

        def request(self, method, path, body=None):
            if method == "GET" and path == "/api/state?view=compact":
                return {"runtime_mode": "light"}
            self.posts.append((method, path, body))
            return {"status": "ok"}

    fake = FakeClient()
    monkeypatch.setattr(cli, "_client", lambda args: fake)
    monkeypatch.setattr(cli, "_print_json", lambda *a, **k: None)

    rc = cli._evolve_command(SimpleNamespace(evolve_command="start", objective=[]))

    assert rc == 1
    # Never POSTed the /evolve on command in light mode.
    assert fake.posts == []


@pytest.mark.parametrize("target_packaged", [True, False])
def test_cli_evolve_start_reads_the_target_servers_installation(monkeypatch, target_packaged):
    """#6067: `/evolve on` answers "ok" before the server refuses it, so the CLI says the target's own cause and sends
    nothing. The target decides, never the installation this command runs from."""
    from ouroboros import cli, launch_roots

    monkeypatch.setattr(launch_roots, "packaged_body", lambda *_a: not target_packaged)
    evolution = ({"enabled": False, "status": "packaged_installation", "detail": lifecycle.PACKAGED_BLOCK}
                 if target_packaged else {"enabled": False, "status": "disabled", "detail": "Evolution mode is off."})
    said, posts = [], []

    def request(method, path, body=None):
        if method == "GET":
            assert path == "/api/state?view=compact"
            return {"runtime_mode": "pro", "evolution_state": evolution}
        posts.append((path, body))
        return {"status": "ok"}

    monkeypatch.setattr(cli, "_client", lambda _args: SimpleNamespace(request=request))
    monkeypatch.setattr(cli, "_print_json", said.append)
    code = cli._evolve_command(SimpleNamespace(evolve_command="start", objective=["tidy", "up"]))
    if target_packaged:
        assert (code, posts, said) == (1, [], [{"error": lifecycle.PACKAGED_BLOCK, "runtime_mode": "pro"}])
    else:
        assert (code, posts, said) == (0, [("/api/command", {"cmd": "/evolve on tidy up"})], [{"status": "ok"}])


def test_assign_tasks_cancels_pending_evolution_in_light_mode(tmp_path, monkeypatch):
    import supervisor.workers as workers
    import supervisor.queue as queue
    from supervisor import state as supervisor_state
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_time import terminal_time_fact

    supervisor_state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    st = supervisor_state.load_state()
    st["spent_usd"] = 0.0
    supervisor_state.save_state(st)

    orig_drive = workers.DRIVE_ROOT
    orig_q_drive = queue.DRIVE_ROOT
    workers.DRIVE_ROOT = tmp_path
    queue.DRIVE_ROOT = tmp_path
    workers.WORKERS.clear()
    workers.RUNNING.clear()
    workers.PENDING[:] = [{"id": "evo1", "type": "evolution", "text": "x"}]
    queue.PENDING = workers.PENDING
    observed = "2026-10-10T10:00:00+00:00"
    monkeypatch.setattr("ouroboros.task_results.utc_now_iso", lambda: observed)
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "light blocked")
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)

    try:
        workers.assign_tasks()
    finally:
        workers.DRIVE_ROOT = orig_drive
        queue.DRIVE_ROOT = orig_q_drive
        workers.PENDING[:] = []

    assert all(t.get("type") != "evolution" for t in workers.PENDING)
    stored = load_task_result(tmp_path, "evo1")
    assert stored["status"] == "cancelled"
    clock = terminal_time_fact(stored)
    assert (clock["source"], clock["occurred_at"]) == ("supervisor_cancel", observed)
    assert not stored.get("started_at") and "cancel_origin" not in stored
    from ouroboros.project_dialogue import _completion_verdict

    assert stored["outcome_axes"]["execution"]["cancel_policy_reason"] == "evolution_disabled_in_light_mode"
    assert "Evolution is off while Access is Light" in _completion_verdict(stored, {})


def test_light_mode_cancel_states_its_own_cause_over_the_pause_a_row_still_carries(tmp_path, monkeypatch):
    """#3212: a budget pause leaves its code and record on the evolution row; the cancel before assignment is the
    light-mode policy, so no card or Continue refusal reads that pause as its cause."""
    import supervisor.workers as workers
    import supervisor.queue as queue
    from supervisor import state as supervisor_state
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.task_results import load_task_result, write_task_result

    supervisor_state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    st = supervisor_state.load_state()
    st["spent_usd"] = 0.0
    supervisor_state.save_state(st)
    independent = {"objective": {"status": "not_evaluated", "source": "none"},
                   "review": {"status": "skipped", "trigger": "not_evaluated"}}  # axes that are no part of the cause
    write_task_result(tmp_path, "evo1", "scheduled", reason_code="budget_exhausted", outcome_axes=independent, resource_limit={
        "status": "paused_before_dispatch", "scope": "global", "physical_calls": 0, "replay_safe": True,
        "auto_resume": False, "resume_policy": "manual_same_generation", "paused_at": "2026-11-17T09:00:00+00:00"})

    orig_drive = workers.DRIVE_ROOT
    orig_q_drive = queue.DRIVE_ROOT
    workers.DRIVE_ROOT = tmp_path
    queue.DRIVE_ROOT = tmp_path
    workers.WORKERS.clear()
    workers.RUNNING.clear()
    workers.PENDING[:] = [{"id": "evo1", "type": "evolution", "text": "x"}]
    queue.PENDING = workers.PENDING
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "light blocked")
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)

    try:
        workers.assign_tasks()
    finally:
        workers.DRIVE_ROOT = orig_drive
        queue.DRIVE_ROOT = orig_q_drive
        workers.PENDING[:] = []

    stored = load_task_result(tmp_path, "evo1")
    execution = stored["outcome_axes"]["execution"]
    assert stored["status"] == stored["reason_code"] == execution["reason_code"] == "cancelled"
    assert {key: stored["outcome_axes"][key] for key in independent} == independent, "its other axes stay"
    assert execution["cancel_policy_reason"] == "evolution_disabled_in_light_mode" and "earlier_stop" not in execution
    assert _completion_verdict(stored, {}) == "Evolution is off while Access is Light."
    assert continuation_eligibility(stored, "evo1")["refusal"] == "interruption_cause_unrecorded"


@pytest.fixture
def queued_cycle(tmp_path, monkeypatch):
    """An admitted Evolution task on a real queue and store beside one free worker: what the worker is given, what the
    owner is told and why the queue is saved."""
    from supervisor import queue, state, workers
    from ouroboros.task_results import write_task_result
    from tests.worker_pool_support import affirm_ready, fixed_pool

    monkeypatch.setenv("TOTAL_BUDGET", "100")
    state.init(tmp_path)
    state.save_state({**state.load_state(), "spent_usd": 0.0, "owner_chat_id": 1})
    write_task_result(tmp_path, "evo1", "scheduled")
    pending, given, said, saved = [{"id": "evo1", "type": "evolution", "text": "x", "admitted_dispatch": "none"}], [], [], []
    free = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, in_q=SimpleNamespace(put=given.append)))
    for module in (workers, queue):
        monkeypatch.setattr(module, "DRIVE_ROOT", tmp_path)
        monkeypatch.setattr(module, "PENDING", pending)
        monkeypatch.setattr(module, "RUNNING", {})
    monkeypatch.setattr(workers, "WORKERS", {0: free})
    fixed_pool(monkeypatch)
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", tmp_path / "state" / "queue_snapshot.json")
    monkeypatch.setattr(workers, "send_with_budget", lambda _chat, text, **_fields: said.append(text))
    persist = queue.persist_queue_snapshot
    monkeypatch.setattr(queue, "persist_queue_snapshot",
                        lambda reason="", **fields: (saved.append(reason), persist(reason=reason, **fields))[1])
    return SimpleNamespace(queue=queue, workers=workers, pending=pending, given=given, said=said, saved=saved)


@pytest.mark.parametrize("packaged, cause", [(False, "Access is Light"), (True, "separate source checkout")])
def test_a_refused_cycle_leaves_the_queue_only_with_its_saved_cancel(tmp_path, monkeypatch, queued_cycle, packaged, cause):
    """#6067: a cancel the store refuses to save was lost with its row, and the task stayed `scheduled` for good. The row
    now waits, no worker gets it and nobody is told it ended; the next pass that can save the cancel ends it once."""
    from ouroboros import task_results
    from supervisor import dispatch_choice

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro" if packaged else "light")
    monkeypatch.setattr(lifecycle, "packaged_body", lambda *_a: packaged)
    failing, patch_document = [True], task_results.patch_document

    def store(*args, **kwargs):
        if failing[0]:
            raise OSError("disk I/O error")
        return patch_document(*args, **kwargs)

    monkeypatch.setattr(task_results, "patch_document", store)
    cycle = queued_cycle
    for _pass in range(2):
        cycle.workers.assign_tasks()
        assert [row["id"] for row in cycle.pending] == ["evo1"] and not (cycle.given or cycle.said or cycle.saved)
        assert task_results.load_task_result(tmp_path, "evo1")["status"] == "scheduled"
        assert dispatch_choice.choose(cycle.queue, 100.0) == []
    with monkeypatch.context() as allowed:  # the refusal alone holds it back
        allowed.setattr(lifecycle, "evolution_block_reason", lambda: "")
        allowed.setattr(cycle.workers, "_evolution_assignment_error", lambda _row: "")
        assert [row["id"] for row in dispatch_choice.choose(cycle.queue, 100.0)] == ["evo1"]

    failing[0] = False
    for _pass in range(2):
        cycle.workers.assign_tasks()
    ended = task_results.load_task_result(tmp_path, "evo1")
    assert ended["status"] == "cancelled" and cause in ended["result"], ended
    assert not cycle.pending and not cycle.given
    assert len(cycle.said) == 1 and cycle.saved.count("evolution_blocked_light") == 1


def test_a_stop_on_a_refused_cycle_ends_it_itself(tmp_path, monkeypatch, queued_cycle):
    """Its Stop's custody saves what the task left and says who stopped it: the refusal writes nothing over it."""
    from ouroboros import cancel_intents
    from ouroboros.task_results import load_task_result

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    done = []
    monkeypatch.setattr(queued_cycle.workers, "get_event_q", lambda **_kw: SimpleNamespace(put=done.append))
    cancel_intents.request_cancel(tmp_path, "evo1", source="http_single", requested_by="owner")
    queued_cycle.workers.assign_tasks()
    assert [row["id"] for row in queued_cycle.pending] == ["evo1"] and not (queued_cycle.given or queued_cycle.said)
    assert load_task_result(tmp_path, "evo1")["status"] == "scheduled"
    queued_cycle.queue.drive_cancel_intent_scope("evo1")
    ended = load_task_result(tmp_path, "evo1")
    assert ended["status"] == "cancelled" and not queued_cycle.pending and [event["task_id"] for event in done] == ["evo1"]
    assert ended["cancel_origin"]["source"] == "http_single" and "light" not in ended["result"].lower(), ended
    assert "evolution_disabled_in_light_mode" not in str(ended)


def test_toggle_evolution_tool_blocked_in_light_mode(monkeypatch):
    from supervisor import events

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    state = {"owner_chat_id": 7}
    sent = []
    ctx = SimpleNamespace(
        load_state=lambda: state,
        save_state=lambda s: state.update(s),
        send_with_budget=lambda chat_id, text, *a, **k: sent.append((chat_id, text)),
        PENDING=[],
        sort_pending=lambda: None,
        persist_queue_snapshot=lambda **k: None,
    )

    events._handle_toggle_evolution({"enabled": True, "objective": "x"}, ctx)

    assert state.get("evolution_mode_enabled") is not True
    assert sent and "light" in sent[0][1].lower()
