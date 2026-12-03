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
        "swarm_receipt": {"huge": "a" * 50000}, "promotion_intent": {"huge": "b" * 50000},
        "mutation_evidence": {"huge": "c" * 50000}, "plan_record": {"huge": "d" * 50000},
        "held_owner_messages": [{"text": "e" * 50000}], "work_order_room_words": "f" * 50000,
        "park_task": {"text": "g" * 50000},
        "budget_pause": {"state": "paused", "reason": "budget", "park_task": {"text": "h" * 50000}},
        "metadata": {
            "wake_cause": "own_clock", "wake_observation": {"projection_text": "i" * 50000},
            "task_contract": {"objective": "j" * 50000},
            "continuation": {"predecessor_task_id": "p0", "owner_sources": ["k" * 50000]},
        },
    }
    compact = compact_list_row(row)
    assert compact["result"] == "Final answer kept for CLI"
    assert compact["metadata"]["wake_cause"] == "own_clock"
    assert compact["metadata"]["continuation"] == {"predecessor_task_id": "p0"}
    assert "park_task" not in compact["budget_pause"]
    for dropped in ("swarm_receipt", "promotion_intent", "mutation_evidence", "plan_record",
                    "held_owner_messages", "work_order_room_words", "park_task"):
        assert dropped not in compact
    assert "wake_observation" not in compact["metadata"] and "task_contract" not in compact["metadata"]

    q = compact_queue_snapshot({
        "ts": "2026-12-03T10:00:00Z", "running": [], "pending": [{
            "id": "t1", "attempt": 1, "task": {
                "id": "t1", "suggested_name": "Work 1", "description": "Do thing",
                "project_admission_hold": {"label": "Waiting", "reason": "project"},
                "_budget_pause_hold": {"reason": "continuation_writer_unsettled", "blockers": ["b1"], "park_task": "x" * 10000},
                "task_contract": {"objective": "huge" * 10000}, "work_order_room_words": "huge" * 10000,
                "metadata": {"wake_observation": "huge" * 10000, "continuation": {"predecessor_task_id": "p0", "owner_sources": ["z" * 10000]}},
            },
        }],
    })
    t = q["pending"][0]["task"]
    assert t["suggested_name"] == "Work 1" and t["project_admission_hold"]["reason"] == "project"
    assert t["_budget_pause_hold"] == {"reason": "continuation_writer_unsettled", "blockers": ["b1"]}
    assert t["metadata"] == {"continuation": {"predecessor_task_id": "p0"}}
    assert "task_contract" not in t and "work_order_room_words" not in t


def test_estimate_delta_logging_and_dominant_host_section_disclosure():
    from ouroboros.context_source_view import _dominant_host_section_fit
    from ouroboros.context_view_facts import context_fit_event_fields

    fields = context_fit_event_fields({"_context_prompt_estimate": 991711}, {"prompt_tokens": 992376})
    assert fields["estimated_prompt_tokens"] == 991711
    assert fields["actual_prompt_tokens"] == 992376
    assert fields["prompt_tokens_estimate_delta"] == 665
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
    assert own_clock_spending_stop(own_ctx, bp.RAIL_DISPATCH_REFUSED, "root") is True
    # Negative direction: owner pause, sleep, authority, children, per-task-cap-only, and ordinary tasks keep parking.
    assert own_clock_spending_stop(own_ctx, bp.RAIL_OWNER_PAUSE, "root") is False
    assert own_clock_spending_stop(own_ctx, bp.RAIL_MODEL_SLEEP, "task") is False
    assert own_clock_spending_stop(own_ctx, bp.RAIL_BILLING_AUTHORITY, "task") is False
    assert own_clock_spending_stop(child_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is False
    assert own_clock_spending_stop(cap_only_ctx, bp.RAIL_GRACEFUL_CEILING, "root") is False
    assert own_clock_spending_stop(cap_only_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is True
    assert own_clock_spending_stop(user_ctx, bp.RAIL_GLOBAL_EXHAUSTED, "global") is False

    # _settle_wake on a budget-stopped wake keeps OBSERVATION_STATE_KEY unadvanced and resets backoff.
    store_state = {"bg_consciousness_enabled": True}
    from supervisor import state as sup_state
    monkeypatch.setattr(sup_state, "load_state", lambda: dict(store_state))
    monkeypatch.setattr(sup_state, "update_state", lambda fn: fn(store_state))
    boundary = {"task_id": "w1", "captured_at": "2026-12-03T06:00:00+00:00"}
    write_task_result(tmp_path, "w1", "cancelled", reason_code="budget_exhausted",
                      metadata={**own_meta, clock_mod.WAKE_OBSERVATION_KEY: {"accepted_boundary": boundary}})
    assert is_budget_stopped_wake({"status": "cancelled", "reason_code": "budget_exhausted"}) is True
    assert is_budget_stopped_wake({"status": "completed", "reason_code": "final_message"}) is False

    clock = clock_mod.BackgroundConsciousness(tmp_path, tmp_path / "repo", lambda: 1, now=1000.0)
    clock._own_wake = {"task_id": "w1", "wake_cause": "own_clock", "initiator": "consciousness", "finished": False}
    clock._backoff = 8
    clock._wake_finished("w1", False, metadata=own_meta, pooled=True)
    assert clock_mod.OBSERVATION_STATE_KEY not in store_state
    assert clock._backoff == 1 and clock._last_wake_outcome == "stopped:budget" and clock.live_wake() == ""

    desc = describe_consciousness_state({"last_wake_outcome": "stopped:budget",
                                         "next_wake_at": "2099-12-03T10:00:00+00:00"}, True)
    assert desc["status"] == "sleeping" and "spending limit" in desc["detail"]
    assert memory_fallback.fallback_active() is False


def test_runtime_context_refresh_heals_bloated_resume_and_preserves_clean_prefix(tmp_path):
    from ouroboros.context_sections import refresh_runtime_section_in_messages, runtime_host_section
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
    # 1. Shorter (Nano) form with baked park_task inside works_lines gets healed while keeping coordination ledger.
    assert "park_task" in section.operative_view
    msgs_nano = [{"role": "system", "content": [{"type": "text", "text": "## Prefix\nkeep\n\n" + section.operative_view}]}]
    _, changed = refresh_runtime_section_in_messages(msgs_nano, only_if_smaller=True)
    assert changed is True
    text_after = msgs_nano[0]["content"][0]["text"]
    assert "park_task" not in text_after and "## Task-tree coordination ledger\nkeep me" in text_after
    assert len(text_after) < 5000

    # 2. Already-clean Runtime context is a strict no-op (preserves prompt cache).
    _, changed_again = refresh_runtime_section_in_messages(msgs_nano, only_if_smaller=True)
    assert changed_again is False
    assert "park_task" not in work_line({"task_id": "ef5e", "state": "pending", "title": "Own time",
                                         "room": {"chat_id": 1, "project_id": "", "project_name": ""},
                                         "open_questions": [], "waiting": []})
