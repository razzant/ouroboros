"""Regression tests for closed stop projections, sibling park_task custody, /api/tasks compaction,
fallback toast gating, input estimate-delta logging, own-clock spending-limit stops, and Runtime refresh."""
from __future__ import annotations

import json
from types import SimpleNamespace


def test_stop_view_closes_custody_and_preserves_distinct_presses():
    from ouroboros.work_stop import refusal_view, stop_presentation, stop_view

    by = {"actor": "owner", "text": "hold on", "at": "2026-12-03T10:00:00Z"}
    raw_stop = {
        "scope": "member", "cause": "money", "release": "resume", "ui_code": "budget_paused",
        "reason": "budget", "state": "paused", "pause_id": "p1", "pause_generation": 2,
        "paused_at": 1796289545.0, "by": by, "fence_id": "f1", "generation": 1, "request_id": "r1",
        "park_task": {"id": "t1", "text": "x" * 50000},
        "checkpoint": {"secret": "internal"},
        "local_producers": {"quiescent": True},
        "external_runs": [{"run_id": "run-1"}],
        "resume_point": {"phase": "after_tools"},
        "source_ref": {"path": "internal.json"},
        "future_unknown_custody": {"nested": [1, 2, 3]},
        "requests": {
            "r1": {"by": by, "fence_id": "f1", "generation": 1},
            "r2": {"by": by, "fence_id": "f1", "generation": 1},  # distinct request_id, same words: kept
        },
        "member_stop": {"scope": "member", "cause": "pause", "park_task": {"huge": "y" * 20000}},
    }
    projected = stop_view(raw_stop)
    for forbidden in ("park_task", "checkpoint", "local_producers", "external_runs", "resume_point",
                      "source_ref", "requests", "future_unknown_custody"):
        assert forbidden not in projected
    assert "park_task" not in projected["member_stop"]
    assert projected["by"] == by
    assert projected["other_presses"] == [{"request_id": "r2", "by": by, "fence_id": "f1", "generation": 1}]
    assert stop_view(projected) == projected  # strictly idempotent

    # Carried pre-populated stop/refusal on task also gets sanitized by stop_presentation.
    view = stop_presentation({"id": "t1", "stop": raw_stop, "refusal": {"reason": "restore_failed", "park_task": "leak"}})
    assert "park_task" not in view["stop"] and "requests" not in view["stop"]
    assert view["refusal"] == {"reason": "restore_failed"}
    assert refusal_view({"reason": "restore_failed", "unknown_blob": "nope"}) == {"reason": "restore_failed"}


def test_live_roots_hides_custody_and_changes_token_on_stop_press_change(tmp_path):
    from ouroboros.owner_pause import next_fence
    from ouroboros.peer_roster import live_root_catalogue
    from tests._shared import write_queue_document
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso

    by1 = {"actor": "owner", "text": "first pause", "at": "2026-12-03T10:00:00Z"}
    fence1 = next_fence("r1", {}, "req-1", {"by": by1})
    write_task_result(tmp_path, "r1", "running", title="Root 1", chat_id=1,
                      owner_pause=fence1,
                      budget_pause={"state": "paused", "pause_id": "p1", "task_attempt": 1,
                                    "reason": "budget", "park_task": {"id": "r1", "text": "z" * 100000}})
    write_queue_document(tmp_path / "state/queue_snapshot.json", {
        "ts": utc_now_iso(), "pending": [], "running": [{"id": "r1", "attempt": 1, "task": {"id": "r1", "chat_id": 1}}],
    })
    page1 = live_root_catalogue(tmp_path, limit=1)
    serialized = json.dumps(page1)
    assert "park_task" not in serialized and len(serialized) < 5000

    # Adding a distinct second Pause press changes the pagination token.
    by2 = {"actor": "owner", "text": "second press words", "at": "2026-12-03T10:05:00Z"}
    fence2 = {**fence1, "requests": {**fence1["requests"], "req-2": {"by": by2, "fence_id": fence1["fence_id"], "generation": 1}}}
    write_task_result(tmp_path, "r1", "running", title="Root 1", chat_id=1, owner_pause=fence2)
    page2 = live_root_catalogue(tmp_path, limit=1, snapshot=page1["snapshot"])
    assert page2.get("error", {}).get("code") == "LIVE_ROOTS_SNAPSHOT_CHANGED"


def test_park_task_sibling_lifecycle_and_terminal_hot_facts_cleanup(tmp_path):
    from ouroboros import budget_pause as bp, store, store_hot_facts as hot
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(tmp_path, "t-direct", "running", chat_id=1, _is_direct_chat=True)
    park = {"id": "t-direct", "_is_direct_chat": True, "text": "direct prompt", "task_contract": {"objective": "x"}}
    bp.set_budget_pause(tmp_path, "t-direct", {
        "pause_id": "p1", "state": bp.STATE_PAUSING, "task_attempt": 1, "reason": "budget",
        "source_ref": {"path": "cp.json"}, "park_task": park,
    })
    # Stored as sibling outside budget_pause; hot column equals budget_pause (<1 KB, no park_task).
    doc = load_task_result(tmp_path, "t-direct", strict=True)
    assert doc["park_task"] == park
    assert "park_task" not in doc["budget_pause"]
    assert "park_task" not in bp.budget_pause_row(tmp_path, "t-direct")
    assert hot.pausing_envelopes(tmp_path) == {"t-direct": park}

    # Resuming clears park_task from the task document.
    bp.set_budget_pause(tmp_path, "t-direct", {
        **bp.budget_pause_row(tmp_path, "t-direct"), "state": bp.STATE_RESUMED,
    }, expected_pause_id="p1")
    assert "park_task" not in load_task_result(tmp_path, "t-direct", strict=True)

    # Terminal task without open external custody clears budget_pause_state and strips legacy park_task from hot facts.
    write_task_result(tmp_path, "t-zombie", "running", chat_id=1)
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "t-zombie", "status": "cancelled", "_schema_version": 1,
                        "budget_pause": {"state": "paused", "pause_id": "pz", "task_attempt": 1,
                                         "park_task": {"id": "t-zombie", "text": "huge" * 5000}}})
        assert txn.row("t-zombie", "budget_pause_state") == ""
        assert "park_task" not in txn.row("t-zombie", "budget_pause_facts")

    # Terminal task WITH open external_custody retains its indexed state so cold custody remains discoverable.
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "t-ext", "status": "cancelled", "_schema_version": 1,
                        "budget_pause": {"state": "paused", "pause_id": "pe", "task_attempt": 1,
                                         "external_custody": {"state": "accepted", "runs": ["r1"]}}})
        assert txn.row("t-ext", "budget_pause_state") == "paused"


def test_task_list_and_queue_projection_drop_megabyte_carriers_while_keeping_ui_fields():
    from ouroboros.gateway.task_list_projection import compact_list_row, compact_queue_snapshot

    row = {
        "task_id": "t1", "status": "completed", "result": "Final answer kept for CLI",
        "final_answer": "Final answer kept for CLI",
        "artifacts": [{"name": "out.txt", "bytes": 12}],
        "swarm_efficiency": {"observed_started": 0},
        "swarm_receipt": {"schema_version": 1, "state": "closed", "revision": 2,
                          "coverage": {"tree": "complete", "actors_observed": 1, "gaps": []},
                          "actor_intervals": [{"id": "task:t1", "kind": "supervisor"}],
                          "refused_starts": [], "cost": {"total_usd": None},
                          "mind_comparison": {"value": "w" * 50000}},
        "swarm_comparison": "w" * 50000,
        "artifact_bundle": {"status": "complete", "records": [{"path": "a.txt", "sha256": "x" * 50000}]},
        "promotion_intent": {"huge": "b" * 50000},
        "mutation_evidence": {"huge": "c" * 50000}, "plan_record": {"huge": "d" * 50000},
        "held_owner_messages": [{"text": "e" * 50000}], "work_order_room_words": "f" * 50000,
        "work_order_room_gaps": ["f" * 50000], "governing_owner_words_gaps": {"0" * 64: "gap", "1" * 64: "gap"},
        "_update_quiz_post_answer": {"rows": [{"text": "limit" * 10000}]},
        "park_task": {"text": "g" * 50000},
        "budget_pause": {"state": "paused", "reason": "budget", "park_task": {"text": "h" * 50000}},
        "metadata": {
            "subagents_mode": "auto", "wake_cause": "own_clock", "wake_observation": {"projection_text": "i" * 50000},
            "task_contract": {"objective": "j" * 50000}, "input_manifest": {"files": ["z" * 50000]},
            "work_order_room_gaps": ["f" * 50000], "governing_owner_words_gaps": {"0" * 64: "gap", "1" * 64: "gap"},
            "continuation": {"predecessor_task_id": "p0", "owner_sources": ["k" * 50000]},
        },
    }
    compact = compact_list_row(row)
    assert compact["result"] == compact["final_answer"] == "Final answer kept for CLI"
    assert compact["artifacts"] == [{"name": "out.txt", "bytes": 12}]
    assert compact["swarm_receipt"] == {"summary_only": True, "detail_task_id": "t1", "state": "closed",
                                        "revision": 2, "coverage": {"tree": "complete", "actors_observed": 1},
                                        "refused_starts_count": 0}
    assert compact["swarm_efficiency"] == {"observed_started": 0}
    assert compact["swarm_comparison_omitted"] is True and "swarm_comparison" not in compact
    assert compact["artifact_bundle"] == {"status": "complete"}
    assert compact["metadata"]["wake_cause"] == "own_clock"
    assert compact["metadata"]["continuation"] == {"predecessor_task_id": "p0"}
    assert "park_task" not in compact["budget_pause"] and "input_manifest" not in compact["metadata"]
    for dropped in ("promotion_intent", "mutation_evidence", "plan_record",
                    "held_owner_messages", "_update_quiz_post_answer", "work_order_room_words", "work_order_room_gaps",
                    "governing_owner_words_gaps", "park_task"):
        assert dropped not in compact
    assert not {"wake_observation", "task_contract", "work_order_room_gaps",
                "governing_owner_words_gaps"} & set(compact["metadata"])

    q = compact_queue_snapshot({
        "ts": "2026-12-03T10:00:00Z", "running": [], "budget_root_fences": [
            {"root_task_id": "root-1", "fence_id": "f1", "status": "paused", "cause": "owner_pause", "park_task": "leak"},
        ], "pending": [{
            "id": "t1", "attempt": 1, "task": {
                "id": "t1", "suggested_name": "Work 1", "description": "Do thing",
                "project_admission_hold": {"label": "Waiting", "reason": "project"},
                "_budget_pause_hold": {"reason": "continuation_writer_unsettled", "blockers": ["b1"], "park_task": "x" * 10000},
                "task_contract": {"objective": "huge" * 10000}, "work_order_room_words": "huge" * 10000,
                "work_order_room_gaps": ["huge" * 10000],
                "metadata": {"wake_observation": "huge" * 10000, "delegation_role": "subagent", "timeout_retry_from": "t0",
                             "continuation": {"predecessor_task_id": "p0", "work_id": "w0", "work_name": "Ship release",
                                              "owner_sources": ["z" * 10000]}},
            },
        }],
    })
    assert q["budget_root_fences"][0]["root_task_id"] == "root-1" and "park_task" not in q["budget_root_fences"][0]
    t = q["pending"][0]["task"]
    assert t["suggested_name"] == "Work 1" and t["project_admission_hold"]["reason"] == "project"
    assert t["_budget_pause_hold"] == {"reason": "continuation_writer_unsettled", "blockers": ["b1"]}
    assert t["metadata"] == {"delegation_role": "subagent", "timeout_retry_from": "t0",
                             "continuation": {"predecessor_task_id": "p0", "work_id": "w0", "work_name": "Ship release"}}
    assert not {"task_contract", "work_order_room_words", "work_order_room_gaps"} & set(t)


def test_compact_task_pause_applies_the_failed_return_before_dropping_the_grant():
    from ouroboros.budget_pause import exact_pause_marker
    from ouroboros.gateway.task_list_projection import compact_list_row, compact_queue_snapshot

    grant = {"grant_id": "g", "revoked_at": 2, "return_refusal": "saved_work_unverified"}
    pause = {"state": "paused", "pause_id": "p", "task_attempt": 1, "grant": grant, "source_ref": {"path": "private"}}
    for fields in ({"reason": "authority", "cause": "read_failed", "auto_resume": True},
                   {"reason": "sleep", "auto_resume": False}):
        stored = {**pause, **fields}
        listed = compact_list_row({"task_id": "wake", "status": "scheduled", "budget_pause": stored},
                                  project_public=True)["budget_pause"]
        queued = compact_queue_snapshot({"pending": [{"task": {"_budget_pause": exact_pause_marker(stored)}}]})
        marker = queued["pending"][0]["task"]["_budget_pause"]
        assert listed == {"state": "paused", "pause_id": "p", "reason": fields["reason"],
                          "cause": "saved_work_unverified", "auto_resume": False}
        assert marker["cause"] == listed["cause"] and marker["auto_resume"] is False
        assert stored == {**pause, **fields}

    for fields in ({"cause": "safety_record_unwritable", "auto_resume": False},
                   {"reason": [], "cause": "unknown", "auto_resume": False},
                   {"cause": "read_failed", "auto_resume": True, "grant": {**grant, "consumed_at": 1}}):
        listed = compact_list_row({"budget_pause": {**pause, "reason": "authority", **fields}})["budget_pause"]
        assert listed["cause"] == fields["cause"] and listed["auto_resume"] is fields["auto_resume"]
        assert "grant" not in listed


def test_swarm_list_projection_distinguishes_unknown_and_omitted_evidence():
    from ouroboros.gateway.task_list_projection import compact_list_row

    task = {"task_id": "t1"}
    huge = "x" * 50000
    assert compact_list_row({**task, "swarm_comparison_omitted": {"forged": [huge]}}) == task
    assert compact_list_row({**task, "swarm_receipt": [huge]}) == task
    assert compact_list_row({**task, "swarm_receipt": None}) == {**task, "swarm_receipt": None}
    assert compact_list_row({**task, "swarm_comparison": huge}) == {**task, "swarm_comparison_omitted": True}
    for receipt in ({}, {"state": huge, "revision": True, "coverage": {"tree": huge, "actors_observed": []},
                        "refused_starts": {}, "refused_starts_count": 0, "summary_only": [huge],
                        "detail_task_id": "other"}):
        assert compact_list_row({**task, "swarm_receipt": receipt}) == {**task, "swarm_receipt": {
            "summary_only": True, "detail_task_id": "t1",
        }}


def test_estimate_delta_logging_and_dominant_host_section_disclosure():
    from ouroboros.context_source_view import _dominant_host_section_fit
    from ouroboros.context_view_facts import context_fit_event_fields

    fields = context_fit_event_fields({"_context_prompt_estimate": 991711}, {"prompt_tokens": 992376})
    assert fields["estimated_prompt_tokens"] == 991711
    assert fields["actual_prompt_tokens"] == 992376
    assert fields["prompt_tokens_estimate_delta"] == 665
    zero_reply = context_fit_event_fields({"_context_prompt_estimate": 3000}, {"prompt_tokens": 0})
    assert zero_reply["actual_prompt_tokens"] == 0 and zero_reply["prompt_tokens_estimate_delta"] == -3000
    no_reply = context_fit_event_fields({"_context_prompt_estimate": 5000})
    assert "actual_prompt_tokens" not in no_reply and "prompt_tokens_estimate_delta" not in no_reply

    bloated = [{"role": "system", "content": "## Intro\nshort\n\n## Runtime context\n\n" + ("x" * 20000)}]
    fit = _dominant_host_section_fit(bloated)
    assert fit is not None and fit["dominant_host_section"]["heading"] == "## Runtime context"
    assert fit["dominant_host_section"]["chars"] >= 20000
    assert _dominant_host_section_fit([{"role": "system", "content": "plain text without headings"}]) is None


def test_own_clock_spending_stop_policy_and_observation_cursor_preservation(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, consciousness as clock_mod, memory_fallback
    from ouroboros.consciousness_hold import is_budget_stopped_wake, own_clock_spending_stop
    from ouroboros.consciousness_view import describe_consciousness_state
    from ouroboros.task_results import write_task_result

    own_meta = {"wake_cause": "own_clock", "initiator": "consciousness", "root_cost_ceiling_source": "allowance"}
    own_ctx = SimpleNamespace(task_id="w1", root_task_id="w1", task_metadata=own_meta)
    child_ctx = SimpleNamespace(task_id="c1", root_task_id="w1", task_metadata=own_meta)
    cap_only_ctx = SimpleNamespace(task_id="w2", root_task_id="w2",
                                   task_metadata={**own_meta, "root_cost_ceiling_source": "per_task_cap"})
    user_ctx = SimpleNamespace(task_id="u1", root_task_id="u1", task_metadata={})

    assert own_clock_spending_stop(own_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is True
    assert own_clock_spending_stop(own_ctx, bp.RAIL_GRACEFUL_CEILING, "root") is True
    assert own_clock_spending_stop(own_ctx, bp.RAIL_DISPATCH_REFUSED, "global") is True
    # Physical root-scope refusal fires on root_limit_usd (per-task cap), so it keeps parking.
    assert own_clock_spending_stop(own_ctx, bp.RAIL_DISPATCH_REFUSED, "root") is False
    # Lowered per-task cap below rolling allowance or lifted producer allowance keeps parking.
    lowered = SimpleNamespace(root_cap_usd=2.0, ceiling_usd=10.0)
    assert own_clock_spending_stop(own_ctx, bp.RAIL_GRACEFUL_CEILING, "root", cost_ceiling=lowered) is False
    lifted_ctx = SimpleNamespace(task_id="w3", root_task_id="w3",
                                 task_metadata={**own_meta, "producer_allowance_lifted": {"at": "2026-12-03"}})
    assert own_clock_spending_stop(lifted_ctx, bp.RAIL_GRACEFUL_CEILING, "root") is False
    # Negative direction: owner pause, sleep, authority, children, per-task-cap-only, and ordinary tasks keep parking.
    assert own_clock_spending_stop(own_ctx, bp.RAIL_OWNER_PAUSE, "root") is False
    assert own_clock_spending_stop(own_ctx, bp.RAIL_MODEL_SLEEP, "task") is False
    assert own_clock_spending_stop(own_ctx, bp.RAIL_BILLING_AUTHORITY, "task") is False
    assert own_clock_spending_stop(child_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is False
    assert own_clock_spending_stop(cap_only_ctx, bp.RAIL_GRACEFUL_CEILING, "root") is False
    assert own_clock_spending_stop(cap_only_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is True
    assert own_clock_spending_stop(user_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is False
    # An allowance wake resumed under a renewed per_task_cap keeps parking (effective renewed source governs).
    from ouroboros.consciousness_allowance import RESUMED_ALLOWANCE_KEY
    write_task_result(tmp_path, "w-renewed-cap", "running", metadata=own_meta,
                      **{RESUMED_ALLOWANCE_KEY: {"additional_usd": 2.0, "ceiling_usd": 4.0, "source": "per_task_cap"}})
    renewed_ctx = SimpleNamespace(task_id="w-renewed-cap", root_task_id="w-renewed-cap",
                                  drive_root=tmp_path, task_metadata=own_meta)
    assert own_clock_spending_stop(renewed_ctx, bp.RAIL_GRACEFUL_CEILING, "root") is False
    # Policy-unverified ceiling (bare or suffixed) and unreadable task record fail closed (park instead of stopping).
    from ouroboros.task_pacing import COST_BASIS_POLICY_UNVERIFIED
    for bad_basis in (COST_BASIS_POLICY_UNVERIFIED, f"{COST_BASIS_POLICY_UNVERIFIED}(producer_allowance)"):
        assert own_clock_spending_stop(
            own_ctx, bp.RAIL_GRACEFUL_CEILING, "root",
            cost_ceiling=SimpleNamespace(root_cap_usd=None, ceiling_usd=2.0, basis=bad_basis),
        ) is False
    from ouroboros import task_results as tr_mod
    with monkeypatch.context() as mp:
        mp.setattr(tr_mod, "load_task_result", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("StoreBusy")))
        assert own_clock_spending_stop(renewed_ctx, bp.RAIL_GRACEFUL_CEILING, "root") is False

    # End-to-end production pipeline: derive_loop_outcome -> _durable_terminal_status -> _store_task_result -> _settle_wake.
    from ouroboros.agent_task_pipeline import _durable_terminal_status
    from ouroboros.consciousness_wake import wake_authorship
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE
    from ouroboros.project_dialogue import outcome_phase

    env = SimpleNamespace(drive_root=tmp_path)
    usage = {"execution_status": "cancelled", "reason_code": "budget_exhausted", "terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE}
    derived = derive_loop_outcome("Background consciousness wake-up stopped at spending limit.", usage, {})
    exec_status = derived["outcome_axes"]["execution"]["status"]
    assert exec_status == "cancelled" and derived["reason_code"] == "budget_exhausted"
    durable_status = _durable_terminal_status(env, {"id": "w1"}, exec_status, existing={},
                                              usage=usage, reason_code=derived["reason_code"])
    assert durable_status == "cancelled"

    store_state = {"bg_consciousness_enabled": True}
    from supervisor import state as sup_state
    monkeypatch.setattr(sup_state, "load_state", lambda: dict(store_state))
    monkeypatch.setattr(sup_state, "update_state", lambda fn: fn(store_state))
    boundary = {"task_id": "w1", "captured_at": "2026-12-03T06:00:00+00:00"}
    stored_row = write_task_result(tmp_path, "w1", durable_status, reason_code=derived["reason_code"],
                                   terminal_origin=TERMINAL_ORIGIN_HOST_NOTICE,
                                   outcome_axes=derived["outcome_axes"],
                                   metadata={**own_meta, clock_mod.WAKE_OBSERVATION_KEY: {"accepted_boundary": boundary}})
    assert outcome_phase(stored_row, {}) == "cancelled" and wake_authorship(stored_row) == "host_notice"
    assert is_budget_stopped_wake(stored_row) is True
    assert is_budget_stopped_wake({"status": "completed", "reason_code": "final_message"}) is False

    clock = clock_mod.BackgroundConsciousness(tmp_path, tmp_path / "repo", lambda: 1, now=1000.0)
    clock._own_wake = {"task_id": "w1", "wake_cause": "own_clock", "initiator": "consciousness", "finished": False}
    clock._backoff = 8
    clock._wake_finished("w1", False, metadata=own_meta, pooled=True)
    assert clock_mod.OBSERVATION_STATE_KEY not in store_state
    assert clock._backoff == 1 and clock._last_wake_outcome == "stopped:budget" and clock.live_wake() == ""

    # _settle_unreported_terminal also settles a budget-stopped cancelled wake after a missed callback.
    clock2 = clock_mod.BackgroundConsciousness(tmp_path, tmp_path / "repo", lambda: 1, now=1000.0)
    clock2._own_wake = {"task_id": "w1", "wake_cause": "own_clock", "initiator": "consciousness", "finished": False}
    clock2._backoff = 4
    from supervisor import queue as sup_queue
    monkeypatch.setattr(sup_queue, "task_settlement_liveness", lambda _tid: False)
    assert clock2._settle_unreported_terminal() is False
    assert clock2._own_wake["finished"] is True and clock2._last_wake_outcome == "stopped:budget" and clock2._backoff == 1
    assert clock_mod.OBSERVATION_STATE_KEY not in store_state

    desc = describe_consciousness_state({"last_wake_outcome": "stopped:budget",
                                         "next_wake_at": "2099-12-03T10:00:00+00:00"}, True)
    assert desc["status"] == "sleeping" and "spending limit" in desc["detail"]
    assert memory_fallback.fallback_active() is False


def test_runtime_context_refresh_heals_bloated_resume_and_preserves_clean_prefix(tmp_path):
    from ouroboros.context_fit import ContextCore, ContextFitPlan, ContextFitProjection
    from ouroboros.context_sections import _sanitize_works_lines_block, refresh_runtime_section_in_messages, runtime_host_section
    from ouroboros.live_works import work_line

    bloated_stop = {"scope": "member", "cause": "money", "release": "resume", "ui_code": "budget_paused",
                    "reason": "budget", "state": "paused", "park_task": {"id": "ef5e", "text": "P" * 50000}}
    runtime_data = {
        "live_works_present": {
            "works": [{"task_id": "ef5e", "title": "Own time", "room": {"chat_id": 1, "project_id": "", "project_name": ""},
                       "state": "pending", "open_questions": [], "waiting": [], "stop": bloated_stop}],
            "incomplete": False,
        },
    }
    section = runtime_host_section(runtime_data, "\n\n## Task-tree coordination ledger\nkeep me")
    assert "park_task" in section.operative_view

    # Build a real ContextFitPlan whose core and projections all hold the bloated Runtime context.
    sys_full = json.dumps([{"type": "text", "text": "## Prefix\nkeep\n\n" + section.full_text}])
    sys_nano = json.dumps([{"type": "text", "text": "## Prefix\nkeep\n\n" + section.operative_view}])
    proj_max = ContextFitProjection(mode="max", system_content_json=sys_full, user_content_json='"hi"',
                                    estimated_tokens=30000, calibrated_tokens=30000, calibration_ratio=1.0)
    proj_low = ContextFitProjection(mode="low", system_content_json=sys_full, user_content_json='"hi"',
                                    estimated_tokens=30000, calibrated_tokens=30000, calibration_ratio=1.0)
    proj_nano = ContextFitProjection(mode="nano", system_content_json=sys_nano, user_content_json='"hi"',
                                     estimated_tokens=30000, calibrated_tokens=30000, calibration_ratio=1.0)
    core = ContextCore(base_prompt="", bible_md="", body_map="", development_md="",
                       semi_stable_text="", dynamic_text=section.full_text, user_content_json='"hi"',
                       dynamic_sections=(section,))
    plan = ContextFitPlan(core_sha256="sha", preferred_mode="max", initial_mode="nano", model="m", provider="p",
                          route_fp="fp", status="ok", stale=False, window_tokens=200000, output_reserve_tokens=8192,
                          user_content_json='"hi"', max_projection=proj_max, low_projection=proj_low,
                          nano_projection=proj_nano, core=core)

    msgs_nano = [proj_nano.system_message(), {"role": "user", "content": "hi"}]
    refreshed_plan, changed = refresh_runtime_section_in_messages(msgs_nano, plan, only_if_smaller=True)
    assert changed is True
    text_after = msgs_nano[0]["content"][0]["text"]
    assert "park_task" not in text_after and "## Task-tree coordination ledger\nkeep me" in text_after
    assert len(text_after) < 5000
    # Reprojecting from the refreshed ContextFitPlan NEVER resurrects park_task in any mode or core field.
    for mode in ("max", "low", "nano"):
        reprojected = refreshed_plan.reproject_transcript(msgs_nano, mode)
        assert "park_task" not in json.dumps(reprojected[0])
    assert "park_task" not in refreshed_plan.core.dynamic_text

    # Already-clean Runtime context is a strict no-op (preserves prompt cache).
    _, changed_again = refresh_runtime_section_in_messages(msgs_nano, refreshed_plan, only_if_smaller=True)
    assert changed_again is False

    # Parser handles refusal= before stop= and 'stop=' substrings inside task titles without corrupting titles.
    tricky = ('- t1 title="fix stop=bad bug" refusal={"reason":"restore_failed","park_task":"leak1"} '
              'stop={"scope":"member","cause":"money","park_task":"leak2"}')
    cleaned, tricky_changed = _sanitize_works_lines_block(tricky)
    assert tricky_changed is True
    assert 'title="fix stop=bad bug"' in cleaned and "leak1" not in cleaned and "leak2" not in cleaned
    assert "park_task" not in work_line({"task_id": "ef5e", "state": "pending", "title": "Own time",
                                         "room": {"chat_id": 1, "project_id": "", "project_name": ""},
                                         "open_questions": [], "waiting": []})

    # Opus W2 B1: a roomy Nano projection holding Runtime WHOLE (with owner dialogue) must NEVER be shortened.
    from ouroboros.work_stop_view import pause_by_text
    from tests._shared import write_queue_document
    from ouroboros.utils import utc_now_iso

    whole_runtime = {
        "live_works_present": {"works": [{"task_id": "old", "state": "running", "title": "Old",
                                          "room": {"chat_id": 1, "project_id": "", "project_name": ""},
                                          "open_questions": [], "waiting": []}], "incomplete": False},
        "main_routing_manifest": {"recent_canonical_dialogue": [{"text": "owner words kept whole"}]},
    }
    whole_sec = runtime_host_section(whole_runtime)
    workpad_quote = '## Project workpad\nQuoted old snapshot:\n## Runtime context\n\n{"live_works_present":{"works":[]}}\n\n'
    nano_whole_sys = json.dumps([{"type": "text", "text": workpad_quote + whole_sec.full_text}])
    nano_whole_proj = ContextFitProjection(mode="nano", system_content_json=nano_whole_sys, user_content_json='"hi"',
                                           estimated_tokens=2000, calibrated_tokens=2000, calibration_ratio=1.0)
    nano_plan = ContextFitPlan(core_sha256="sha2", preferred_mode="nano", initial_mode="nano", model="m", provider="p",
                               route_fp="fp", status="ok", stale=False, window_tokens=200000, output_reserve_tokens=8192,
                               user_content_json='"hi"', max_projection=nano_whole_proj, low_projection=nano_whole_proj,
                               nano_projection=nano_whole_proj, core=None)
    nano_msgs = [nano_whole_proj.system_message(), {"role": "user", "content": "hi"}]
    write_queue_document(tmp_path / "state/queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": []})
    refreshed_nano_plan, did_refresh = refresh_runtime_section_in_messages(nano_msgs, nano_plan, root=tmp_path, only_if_smaller=False)
    assert did_refresh is True
    refreshed_nano_text = json.loads(refreshed_nano_plan.nano_projection.system_content_json)[0]["text"]
    assert "owner words kept whole" in refreshed_nano_text
    assert "retained full runtime section" not in refreshed_nano_text
    assert 'Quoted old snapshot:\n## Runtime context\n\n{"live_works_present":{"works":[]}}' in refreshed_nano_text

    # Astra W2 #7: pause_by_text keeps same-generation press words and excludes released prior generations.
    f = {"fence_id": "f2", "generation": 2, "by": {"actor": "ouroboros", "text": "run checks", "at": "t2"},
         "other_presses": [
             {"request_id": "r1", "fence_id": "f1", "generation": 1, "by": {"actor": "owner", "text": "old deploy", "at": "t1"}},
             {"request_id": "r3", "fence_id": "f2", "generation": 2, "by": {"actor": "owner", "text": "confirm now", "at": "t3"}},
         ]}
    by_line = pause_by_text(f)
    assert "Ouroboros: run checks" in by_line and "owner: confirm now" in by_line and "old deploy" not in by_line
