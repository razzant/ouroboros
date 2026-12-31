"""Phase 1 (cross-task self-evolution): budget refusal guard, V4 config envelope,
and V5 promotion (durable-signal -> gated supervisor apply)."""
from __future__ import annotations

import json
import pathlib
import types

import pytest

import ouroboros.config as config
import ouroboros.post_task_evolution as pte
import supervisor.state as state
from tests._usage_store_testing import ledger_rows


# --- Budget refusal guard (red-team R2.1 / BIBLE P8) --------------------------

def _seed_state(d: pathlib.Path, spent: float = 7.5) -> None:
    (d / "state").mkdir(parents=True, exist_ok=True)
    (d / "state" / "state.json").write_text(
        json.dumps({"spent_usd": spent, "keep": "me"}), encoding="utf-8")
    # Mark the throwaway root as an isolated benchmark data root (reset guard requires it).
    (d / state.ISOLATED_BENCHMARK_SENTINEL).write_text("isolated\n", encoding="utf-8")


def test_budget_reset_refuses_without_isolated_sentinel(tmp_path, monkeypatch):
    """Even with confirm_isolated + matching OUROBOROS_DATA_DIR + a non-home target, reset
    REFUSES unless the isolated-benchmark sentinel is present — this is what protects a
    custom/Drive-backed live data root (which would not match the ~/Ouroboros/data check)."""
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "state.json").write_text(json.dumps({"spent_usd": 5.0}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    assert state.reset_per_task_budget(tmp_path, confirm_isolated=True) is False  # no sentinel
    (tmp_path / state.ISOLATED_BENCHMARK_SENTINEL).write_text("isolated\n", encoding="utf-8")
    assert state.reset_per_task_budget(tmp_path, confirm_isolated=True) is True   # sentinel present


def test_budget_reset_refuses_live_dir(monkeypatch):
    live = (pathlib.Path.home() / "Ouroboros" / "data")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(live))
    assert state.reset_per_task_budget(live, confirm_isolated=True) is False


def test_budget_reset_refuses_without_confirm(tmp_path, monkeypatch):
    _seed_state(tmp_path)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    assert state.reset_per_task_budget(tmp_path, confirm_isolated=False) is False


def test_budget_reset_refuses_without_env(tmp_path, monkeypatch):
    _seed_state(tmp_path)
    monkeypatch.delenv("OUROBOROS_DATA_DIR", raising=False)
    assert state.reset_per_task_budget(tmp_path, confirm_isolated=True) is False


def test_budget_reset_allows_isolated(tmp_path, monkeypatch):
    _seed_state(tmp_path, spent=9.9)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    assert state.reset_per_task_budget(tmp_path, confirm_isolated=True) is True
    after = json.loads((tmp_path / "state" / "state.json").read_text())
    assert after["spent_usd"] == 0.0
    assert after["keep"] == "me"  # non-budget state preserved


def test_budget_reset_never_rewrites_physical_attempt_ledger(tmp_path, monkeypatch):
    from ouroboros.usage_accounting import AttemptRequest, execute_physical_attempt

    _seed_state(tmp_path, spent=0.0)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    execute_physical_attempt(
        AttemptRequest(
            model="local/test",
            provider="local",
            drive_root=tmp_path,
            task_id="instance-1",
            root_task_id="instance-1",
            root_limit_usd=50.0,
            global_limit_usd=500.0,
        ),
        lambda: {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    )
    before = ledger_rows(tmp_path)

    assert state.reset_per_task_budget(tmp_path, confirm_isolated=True) is True
    assert ledger_rows(tmp_path) == before


# --- V4 config envelope -------------------------------------------------------

def test_envelope_defaults_off(monkeypatch):
    monkeypatch.delenv("OUROBOROS_POST_TASK_EVOLUTION", raising=False)
    monkeypatch.delenv("OUROBOROS_POST_TASK_EVOLUTION_CADENCE", raising=False)
    assert config.get_post_task_evolution_enabled() is False
    assert config.get_post_task_evolution_cadence() == "llm"
    assert config.get_post_task_evolution_budget_usd() == 0.0


def test_envelope_enable_parsing(monkeypatch):
    for v in ("true", "1", "yes", "on"):
        monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", v)
        assert config.get_post_task_evolution_enabled() is True
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "false")
    assert config.get_post_task_evolution_enabled() is False


# --- V5 guards ----------------------------------------------------------------

def test_v5_eligibility_and_canonical():
    assert pte._eligible({"type": "task"}) is True
    # Failure is useful input to the opt-in chooser, not a success prerequisite.
    assert pte._eligible({"type": "task", "status": "failed", "success": False}) is True
    assert pte._eligible({"type": "evolution"}) is False
    assert pte._eligible({"type": "deep_self_review"}) is False
    assert pte._eligible({"type": "task", "delegation_role": "subagent"}) is False
    env = types.SimpleNamespace(drive_root=pathlib.Path("/x/data"))
    assert pte._is_canonical_run(env, {}) is True
    assert pte._is_canonical_run(env, {"budget_drive_root": "/y/data"}) is False
    assert pte._is_canonical_run(env, {"budget_drive_root": "/x/data"}) is True


def test_v5_every_n_counter(tmp_path):
    # k=2 -> due on the 2nd, 4th call
    assert pte._counter_due(tmp_path, 2) is False
    assert pte._counter_due(tmp_path, 2) is True
    assert pte._counter_due(tmp_path, 2) is False
    assert pte._counter_due(tmp_path, 2) is True


def test_v5_maybe_promote_off_returns_none(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_POST_TASK_EVOLUTION", raising=False)
    env = types.SimpleNamespace(drive_root=tmp_path)
    assert pte.maybe_promote(env, {"type": "task", "id": "t1"}, None) is None


def test_v5_maybe_promote_light_mode_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    env = types.SimpleNamespace(drive_root=tmp_path)
    assert pte.maybe_promote(env, {"type": "task", "id": "t1"}, None) is None


def test_v5_apply_pending_none_when_no_request(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    assert pte.apply_pending_request(tmp_path) is False


def test_v5_apply_pending_request_activates_gated_campaign(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    # request file with requires_plan_review -> objective must carry the obligation
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(json.dumps({
        "objective": "Refactor X for clarity", "requires_plan_review": True,
        "backlog_id": "abc", "source": "post_task",
    }), encoding="utf-8")

    started = {}
    saved = {}

    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.state as st
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(
        lifecycle,
        "start_evolution_campaign",
        lambda objective, source="", **_kwargs: started.update(objective=objective, source=source) or {"id": "test"},
    )
    monkeypatch.setattr(st, "load_state", lambda: {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False})
    monkeypatch.setattr(st, "save_state", lambda s: saved.update(s))

    def _fake_update_state(mutator, **_kwargs):
        live = {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False}
        mutator(live)
        saved.update(live)
        return live

    monkeypatch.setattr(st, "update_state", _fake_update_state)

    assert pte.apply_pending_request(tmp_path) is True
    assert "plan_task" in started["objective"]  # requires_plan_review carried in
    assert started["source"] == "post_task"
    assert saved["evolution_mode_enabled"] is True
    assert saved["post_task_autostop"] is True
    # one-shot: request consumed
    assert not (tmp_path / "state" / "post_task_evolution_request.json").exists()


def test_evolution_owner_stopped_blocks_post_task_rearm(tmp_path, monkeypatch):
    """v6.52.x owner-stop-persistence fix (CORE regression, inverse of the test above):
    with the durable ``evolution_owner_stopped`` flag set, a queued post-task promotion is
    DROPPED — never used to silently re-arm evolution (no /evolve start). Also covers the
    maybe_promote race where a worker re-wrote the request after the owner-stop cleared it."""
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(json.dumps({
        "objective": "Refactor X for clarity", "requires_plan_review": False, "source": "post_task",
    }), encoding="utf-8")

    started = {}
    saved = {}
    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.state as st
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(lifecycle, "start_evolution_campaign",
                        lambda objective, source="", **_kwargs: started.update(objective=objective, source=source))
    # Owner EXPLICITLY stopped: flag set, evolution disabled, owner present.
    monkeypatch.setattr(st, "load_state",
                        lambda: {"owner_chat_id": 7, "evolution_owner_stopped": True, "evolution_mode_enabled": False})

    def _fake_update_state(mutator, **_kwargs):
        live = {"owner_chat_id": 7, "evolution_owner_stopped": True}
        mutator(live)
        saved.update(live)
        return live
    monkeypatch.setattr(st, "update_state", _fake_update_state)

    assert pte.apply_pending_request(tmp_path) is False
    assert started == {}, "start_evolution_campaign must NOT run while owner-stopped"
    assert "evolution_mode_enabled" not in saved, "no autonomous re-enable while owner-stopped"
    # the (raced) request is dropped so it cannot re-fire on a later idle tick
    assert not (tmp_path / "state" / "post_task_evolution_request.json").exists()


def test_evolution_owner_stopped_does_not_pay_for_the_promotion_question(tmp_path, monkeypatch):
    """#6668 defect 2, the worker side of the owner-stop fix tested above: with the
    envelope on, ``maybe_promote`` looks at the durable ``evolution_owner_stopped``
    sentinel and the drive's saved stop BEFORE ``_decide_promotion`` — an owner-
    stopped evolution never pays for the chooser's model call."""
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr(config, "get_post_task_evolution_cadence", lambda: "llm")
    asked = []
    monkeypatch.setattr(pte, "_decide_promotion", lambda *a, **k: asked.append(a) or {
        "promote": False, "objective": "", "requires_plan_review": True, "backlog_id": ""})
    env = types.SimpleNamespace(drive_root=tmp_path)
    task = {"type": "task", "id": "t1"}

    # The durable owner-stop sentinel: the chooser is never asked.
    import supervisor.state as st
    monkeypatch.setattr(st, "load_state",
                        lambda: {"owner_chat_id": 7, "evolution_owner_stopped": True,
                                 "evolution_mode_enabled": False})
    assert pte.maybe_promote(env, task, None) is None
    assert asked == [], "an owner-stopped evolution does not pay for the promotion question"

    # The sentinel off but a stop saved on the drive (the campaign's stop_intent):
    # likewise — the saved stop is looked at too.
    monkeypatch.setattr(st, "load_state",
                        lambda: {"owner_chat_id": 7, "evolution_owner_stopped": False,
                                 "evolution_mode_enabled": False})
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "evolution_campaign.json").write_text(json.dumps({
        "status": "stopped",
        "stop_intent": {"at": "2026-12-31T00:00:00Z", "source": "owner", "reason": "owner stop"},
    }), encoding="utf-8")
    assert pte.maybe_promote(env, task, None) is None
    assert asked == [], "a stop saved on the drive spares the chooser too"


def test_post_task_apply_still_defers_when_already_enabled(tmp_path, monkeypatch):
    """The pre-existing 'already enabled' guard is NOT stolen by the new owner-stop guard:
    with evolution running (enabled True, NO owner-stop flag) apply DEFERS (returns False)
    and LEAVES the request for the running campaign — the legitimate absorb-restart-verify
    resume relies on enabled staying True and is untouched by this fix."""
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(json.dumps({
        "objective": "X", "requires_plan_review": False,
    }), encoding="utf-8")
    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.state as st
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(st, "load_state", lambda: {"owner_chat_id": 7, "evolution_mode_enabled": True})

    assert pte.apply_pending_request(tmp_path) is False
    # deferred (enabled-guard), NOT dropped — distinct from the owner-stop drop above
    assert (tmp_path / "state" / "post_task_evolution_request.json").exists()


def test_complete_evolution_campaign_is_terminal_and_archives_tx(tmp_path, monkeypatch):
    """complete_evolution_campaign terminally closes (status NOT in {active,paused}),
    archives+pops any in-flight active_transaction, and pops post_task_backlog_id — so a
    stopped campaign carries no dangling commit for a boot reconcile to absorb."""
    import supervisor.queue as queue
    import supervisor.evolution_lifecycle as lifecycle
    monkeypatch.setattr(queue, "DRIVE_ROOT", str(tmp_path))
    lifecycle._write_evolution_campaign({
        "id": "OLD", "status": "active",
        "active_transaction": {"task_id": "t1", "commit_sha": "abc"},
        "post_task_backlog_id": "b1",
    })
    c = lifecycle.complete_evolution_campaign("disabled via owner chat", status="stopped")
    assert c["status"] == "stopped"
    assert c["status"] not in {"active", "paused"}
    assert c.get("completion_reason") == "disabled via owner chat"
    assert "active_transaction" not in c          # popped: no dangling tx for a boot reconcile
    assert "post_task_backlog_id" not in c
    assert c.get("transaction_history")            # archived, not lost


def test_evolve_start_after_stop_mints_fresh_campaign(tmp_path, monkeypatch):
    """A terminal 'stopped' campaign is NOT resurrected: /evolve start mints a FRESH
    campaign (new id, active). Confirms owner re-engagement + that the fresh-mint branch
    already covers terminal statuses (proposal (c) needs no code change)."""
    import supervisor.queue as queue
    import supervisor.evolution_lifecycle as lifecycle
    monkeypatch.setattr(queue, "DRIVE_ROOT", str(tmp_path))
    lifecycle._write_evolution_campaign({"id": "OLD", "status": "stopped"})
    fresh = lifecycle.start_evolution_campaign("new objective", source="owner_chat")
    assert fresh["id"] != "OLD"
    assert fresh["status"] == "active"
    assert fresh["objective"] == "new objective"
    assert fresh.get("cycles_done") == 0


def test_agent_stop_on_top_of_an_owner_stop_keeps_the_owner_stop(tmp_path, monkeypatch):
    """В12 (round 2): a stop remembers who placed it and the key never outlives the stop —
    an agent OFF while the owner's stop stands must not relabel it as the agent's, or the
    agent's next ON would un-stick the owner's stop."""
    from supervisor.events import _handle_toggle_evolution
    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.queue as queue

    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    captured = {}

    def _fake_update_state(mutator, **_kwargs):
        live = {"owner_chat_id": 7, "evolution_owner_stopped": True}  # the owner's stop: no source
        mutator(live)
        captured.update(live)
        return live

    monkeypatch.setattr(state, "update_state", _fake_update_state)
    monkeypatch.setattr(state, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(lifecycle, "complete_evolution_campaign", lambda reason="", *, status="stopped": None)
    monkeypatch.setattr(queue, "stop_evolution_tasks", lambda reason="": {
        "cancelled": [], "already_settled": [], "not_found": [], "failed": [], "intent_write_failed": []})
    ctx = types.SimpleNamespace(PENDING=[], sort_pending=lambda: None, persist_queue_snapshot=lambda reason="": None,
                                send_with_budget=lambda cid, text, **kw: None,
                                load_state=lambda: {"owner_chat_id": 7, "evolution_owner_stopped": True})
    _handle_toggle_evolution({"enabled": False}, ctx)
    assert captured["evolution_owner_stopped"] is True and "evolution_stop_source" not in captured


def test_toggle_evolution_off_wires_owner_stop(tmp_path, monkeypatch):
    """Owner-stop SITE wiring (closes the review gap that the downstream apply_pending_request
    tests could not): _handle_toggle_evolution(enabled=False) must set the durable
    evolution_owner_stopped flag, clear post_task_autostop, terminally close the campaign
    (complete_evolution_campaign — NOT the resumable pause), and drop the queued promotion
    request. A regression dropping any of these reintroduces the autonomous re-arm bug while
    the flag-preseeded apply_pending_request tests still pass."""
    from supervisor.events import _handle_toggle_evolution
    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.queue as queue

    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text("{}", encoding="utf-8")

    captured = {}
    calls = {"complete": [], "start": []}

    def _fake_update_state(mutator, **_kwargs):
        live = {"owner_chat_id": 7}
        mutator(live)
        captured.update(live)
        return live

    monkeypatch.setattr(state, "update_state", _fake_update_state)
    monkeypatch.setattr(state, "DRIVE_ROOT", tmp_path)  # real drop_pending_request target
    monkeypatch.setattr(lifecycle, "complete_evolution_campaign",
                        lambda reason="", *, status="stopped": calls["complete"].append((reason, status)))
    monkeypatch.setattr(lifecycle, "start_evolution_campaign",
                        lambda *a, **k: calls["start"].append((a, k)))
    stop_calls: list = []
    monkeypatch.setattr(
        queue, "stop_evolution_tasks",
        lambda reason="": stop_calls.append(reason) or {
            "cancelled": [], "already_settled": [], "not_found": [],
            "failed": [], "intent_write_failed": [],
        },
    )

    sent = []
    ctx = types.SimpleNamespace(
        PENDING=[{"type": "evolution"}, {"type": "task"}],
        sort_pending=lambda: None,
        persist_queue_snapshot=lambda reason="": None,
        send_with_budget=lambda cid, text, **kw: sent.append(text),
        load_state=lambda: {"owner_chat_id": 7},
    )
    _handle_toggle_evolution({"enabled": False}, ctx)

    assert captured["evolution_mode_enabled"] is False
    assert captured["evolution_owner_stopped"] is True   # durable owner-stop sentinel SET
    assert captured["evolution_stop_source"] == "agent_tool"  # who stopped it: the tool, not the owner
    assert captured["post_task_autostop"] is False       # one-shot autostop cleared
    assert calls["complete"] == [("disabled via agent tool", "stopped")]  # terminal, not pause
    assert sent == ["🧬 Evolution: OFF (via agent tool). The campaign is stopped, and none starts after a task until one is started again"]
    assert calls["start"] == []
    assert not (tmp_path / "state" / "post_task_evolution_request.json").exists()  # request dropped
    # GR2-13: pending evolution tasks are cancelled through the durable-intent +
    # typed-custody stop (stop_evolution_tasks), never pruned in place.
    assert stop_calls == ["disabled via agent tool"]


def test_toggle_evolution_on_clears_owner_stop(tmp_path, monkeypatch):
    """The owner /evolve-start counterpart: _handle_toggle_evolution(enabled=True) CLEARS
    evolution_owner_stopped (the only owner-authorized clear) and mints a fresh campaign — so
    re-engaging after a stop works and the durable flag never sticks True."""
    from supervisor.events import _handle_toggle_evolution
    import supervisor.evolution_lifecycle as lifecycle

    captured = {}
    calls = {"complete": [], "start": []}

    def _fake_update_state(mutator, **_kwargs):
        live = {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False}
        mutator(live)
        captured.update(live)
        return live

    monkeypatch.setattr(state, "update_state", _fake_update_state)
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")  # not light mode
    monkeypatch.setattr(lifecycle, "complete_evolution_campaign",
                        lambda reason="", *, status="stopped": calls["complete"].append((reason, status)))
    monkeypatch.setattr(lifecycle, "start_evolution_campaign",
                        lambda objective="", *, source="", **_kwargs: calls["start"].append((objective, source)) or {"id": "test"})

    ctx = types.SimpleNamespace(
        load_state=lambda: {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False},
        send_with_budget=lambda cid, text, **kw: None,
    )
    _handle_toggle_evolution({"enabled": True, "objective": "improve X"}, ctx)

    assert captured["evolution_mode_enabled"] is True
    assert captured["evolution_owner_stopped"] is False  # cleared on owner start
    assert calls["start"] == [("improve X", "agent_tool")]
    assert calls["complete"] == []


def test_toggle_evolution_start_failure_sends_owner_correction(monkeypatch):
    from supervisor import evolution_lifecycle, events

    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(evolution_lifecycle, "start_evolution_campaign", lambda *a, **k: {})
    sent = []
    ctx = types.SimpleNamespace(
        load_state=lambda: {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False},
        send_with_budget=lambda chat_id, text, **kw: sent.append((chat_id, text)),
    )

    events._handle_toggle_evolution({"enabled": True}, ctx)

    assert sent == [(7, "🧬 Evolution stayed OFF: campaign state could not be created.")]


def test_apply_pending_request_atomic_recheck_aborts_on_raced_owner_stop(tmp_path, monkeypatch):
    """Atomic re-check: if an owner stop sets evolution_owner_stopped AFTER the load_state()
    snapshot passes the chokepoint but BEFORE the enabling update_state (the panic-from-
    another-thread window), _activate_one_shot honors the LIVE flag and refuses to enable.
    The stale campaign the pre-check path minted is terminal-closed and the request dropped;
    apply returns False. Without the re-check this path would flip evolution_mode_enabled True
    against a fresh owner stop."""
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(json.dumps({
        "objective": "Refactor X", "requires_plan_review": False, "source": "post_task",
    }), encoding="utf-8")

    import supervisor.evolution_lifecycle as lifecycle
    calls = {"start": [], "complete": []}
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(lifecycle, "start_evolution_campaign",
                        lambda objective, source="", **_kwargs: calls["start"].append((objective, source)) or {"id": "test"})
    monkeypatch.setattr(lifecycle, "complete_evolution_campaign",
                        lambda reason="", *, status="stopped": calls["complete"].append((reason, status)))
    # Snapshot passes the chokepoint (flag False, not yet enabled)...
    monkeypatch.setattr(state, "load_state",
                        lambda: {"owner_chat_id": 7, "evolution_owner_stopped": False, "evolution_mode_enabled": False})
    saved = {}

    def _fake_update_state(mutator, **_kwargs):
        # ...but by the time of the atomic update the owner stop has landed (raced True).
        live = {"owner_chat_id": 7, "evolution_owner_stopped": True}
        mutator(live)
        saved.update(live)
        return live

    monkeypatch.setattr(state, "update_state", _fake_update_state)

    assert pte.apply_pending_request(tmp_path) is False
    assert calls["start"], "the pre-check path still minted a campaign before the race was seen"
    assert saved.get("evolution_mode_enabled") is not True, "atomic re-check must refuse the enable"
    assert calls["complete"] == [("owner stop raced post-task enable", "stopped")]  # stale campaign closed
    assert not (tmp_path / "state" / "post_task_evolution_request.json").exists()  # request dropped


def test_execute_panic_stop_wires_owner_stop(tmp_path, monkeypatch):
    """Panic is an owner stop: execute_panic_stop sets evolution_owner_stopped + clears
    post_task_autostop in state, terminal-closes the campaign, and drops the queued request
    BEFORE the hard exit. Every destructive teardown op (process/port kills, os._exit) is
    neutralized so the test is safe. Closes the stop-site wiring gap for the panic path."""
    import logging
    import os as _os
    import ouroboros.server_control as sc
    import supervisor.evolution_lifecycle as lifecycle
    import ouroboros.post_task_evolution as pte_mod
    import ouroboros.platform_layer as platform_layer

    saved = {}
    calls = {"complete": [], "drop": []}
    monkeypatch.setattr(state, "load_state", lambda: {"evolution_mode_enabled": True, "post_task_autostop": True})
    monkeypatch.setattr(state, "save_state", lambda s: saved.update(s))

    def _panic_update(mutator, **_kwargs):  # Panic writes FIELDS, bounded, after the kills (#1307)
        live = {"evolution_mode_enabled": True, "post_task_autostop": True}
        mutator(live)
        saved.update(live)
        return live

    monkeypatch.setattr(state, "update_state", _panic_update)
    monkeypatch.setattr(lifecycle, "record_evolution_stop_intent", lambda *a, **k: True)
    monkeypatch.setattr(lifecycle, "complete_evolution_campaign",
                        lambda reason="", *, status="stopped", cleanup_worktree=True, drive_root=None:
                        calls["complete"].append((reason, status, cleanup_worktree, drive_root)))
    monkeypatch.setattr(pte_mod, "drop_pending_request", lambda dr: calls["drop"].append(dr))
    # Neutralize destructive teardown: real process/port kills and the hard exit must not run.
    # The native Panic door also visits retained multiprocessing children.
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda *a, **k: None)
    import ouroboros.tools.shell_process as _shell
    import ouroboros.local_model as _lm
    monkeypatch.setattr(_shell, "kill_all_tracked_subprocesses", lambda *a, **k: None)
    monkeypatch.setattr(_lm, "get_manager", lambda **_: types.SimpleNamespace(stop_server=lambda: None, panic_stop=lambda **_: []))

    class _StopPanic(Exception):
        pass

    def _no_exit(code):
        raise _StopPanic(code)

    monkeypatch.setattr(_os, "_exit", _no_exit)

    import pytest
    consciousness = types.SimpleNamespace(stop=lambda: None)
    with pytest.raises(_StopPanic):
        sc.execute_panic_stop(
            consciousness, data_dir=tmp_path, panic_exit_code=99, log=logging.getLogger("panic-test"),
        )

    assert saved.get("evolution_owner_stopped") is True    # durable owner-stop sentinel SET
    assert saved.get("post_task_autostop") is False         # one-shot autostop cleared
    assert saved.get("evolution_mode_enabled") is False
    # terminal-close + Emergency Stop Invariant: panic must NOT run the mid-cycle git
    # worktree cleanup (cleanup_worktree=False) so nothing delays the panic hard-exit.
    assert calls["complete"] == [("panic stop", "stopped", False, tmp_path)]  # in the folder it saves in (#5015)
    assert calls["drop"] == [tmp_path]                       # queued promotion dropped


def test_complete_evolution_campaign_cleans_worktree_before_popping_tx(tmp_path, monkeypatch):
    """Owner stop mid-cycle: complete_evolution_campaign runs the per-cycle worktree cleanup
    on the in-flight active_transaction BEFORE popping it, so abandoned/unreviewed evolution
    edits are reset instead of left dirty in the live repo. Without this, the pause->complete
    change would skip cleanup — the terminal 'stopped' status makes the cancelled task's
    (async) task_done early-return in update_evolution_campaign_after_task."""
    import supervisor.queue as queue
    import supervisor.evolution_lifecycle as lifecycle
    monkeypatch.setattr(queue, "DRIVE_ROOT", str(tmp_path))
    cleaned = []
    monkeypatch.setattr(lifecycle, "_cleanup_worktree_after_cycle",
                        lambda tx, task_id: cleaned.append((dict(tx), task_id)))
    lifecycle._write_evolution_campaign({
        "id": "OLD", "status": "active",
        "active_transaction": {"task_id": "t9", "commit_sha": "", "base_head": "abc123"},
    })
    c = lifecycle.complete_evolution_campaign("disabled via owner chat", status="stopped")
    assert c["status"] == "stopped"
    assert "active_transaction" not in c            # tx popped AFTER cleanup
    assert len(cleaned) == 1                          # cleanup ran exactly once...
    assert cleaned[0][1] == "t9"                      # ...for the in-flight tx's task
    assert cleaned[0][0].get("task_id") == "t9"       # cleanup saw the tx before it was popped

    # Emergency Stop Invariant: cleanup_worktree=False (panic path) still pops the tx but
    # runs NO git worktree cleanup, so nothing can delay the panic hard-exit.
    (tmp_path / "state" / "evolution_campaign.json").unlink()
    lifecycle._write_evolution_campaign({
        "id": "OLD2", "status": "active",
        "active_transaction": {"task_id": "t10", "commit_sha": "", "base_head": "def456"},
    })
    c2 = lifecycle.complete_evolution_campaign("panic stop", status="stopped", cleanup_worktree=False)
    assert c2["status"] == "stopped"
    assert "active_transaction" not in c2
    assert len(cleaned) == 1                          # unchanged: no cleanup under panic


def test_budget_reset_refuses_target_mismatch(tmp_path, monkeypatch):
    _seed_state(tmp_path)
    other = tmp_path.parent / (tmp_path.name + "_other")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(other))  # env data dir != reset target
    assert state.reset_per_task_budget(tmp_path, confirm_isolated=True) is False


def test_v5_apply_pending_refused_when_budget_floor_unmet(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD", "5.0")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(
        json.dumps({"objective": "x"}), encoding="utf-8")
    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.state as st
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(st, "load_state", lambda: {"owner_chat_id": 7, "spent_usd": 9.0})
    monkeypatch.setattr(st, "budget_remaining", lambda s: 1.0)  # below the 5.0 floor
    assert pte.apply_pending_request(tmp_path) is False


def test_envelope_enable_rides_generic_settings_merge():
    """The post-task self-evolution enable rides the generic owner settings path
    (like ALLOW_MUTATIVE_SUBAGENTS) so the Settings UI On/Off toggle persists."""
    from ouroboros.gateway.settings import _merge_settings_payload

    merged = _merge_settings_payload(
        {"OUROBOROS_POST_TASK_EVOLUTION": "false"},
        {"OUROBOROS_POST_TASK_EVOLUTION": "true"},
    )
    assert merged["OUROBOROS_POST_TASK_EVOLUTION"] == "true"
    # Genuinely owner-endpoint-only keys stay merge-skipped.
    skipped = _merge_settings_payload(
        {"OUROBOROS_RUNTIME_MODE": "advanced"},
        {"OUROBOROS_RUNTIME_MODE": "pro"},
    )
    assert skipped["OUROBOROS_RUNTIME_MODE"] == "advanced"


def test_cadence_normalization_is_strict(monkeypatch):
    """Only off | llm | every_n:<k>=1> are valid; everything else -> llm so a
    malformed value can never force an evolution cycle after every task."""
    from ouroboros.config import get_post_task_evolution_cadence

    for bad in ("every_nonsense", "every_n:", "every_n:0", "every_n:-1", "every:5", "garbage", ""):
        monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION_CADENCE", bad)
        assert get_post_task_evolution_cadence() == "llm", bad
    for good in ("off", "llm", "every_n:1", "every_n:5", "EVERY_N:3"):
        monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION_CADENCE", good)
        assert get_post_task_evolution_cadence() == good.lower(), good


def test_persistent_objective_steers_active_evolution_campaign(monkeypatch):
    """The owner persistent-objective steer is appended (additively) to an ACTIVE
    evolution campaign's task text and the getter round-trips; empty = pure LLM choice."""
    from ouroboros import config
    from supervisor import evolution_lifecycle as lifecycle

    monkeypatch.delenv("OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE", raising=False)
    assert config.get_evolution_persistent_objective() == ""  # default no-op

    monkeypatch.setenv("OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE", "prioritize test coverage")
    assert config.get_evolution_persistent_objective() == "prioritize test coverage"
    monkeypatch.setattr(lifecycle, "_read_evolution_campaign",
                        lambda: {"status": "active", "objective": "Improve X"})
    text = lifecycle.build_evolution_task_text(1)
    assert "prioritize test coverage" in text  # steer appended
    assert "Improve X" in text                  # campaign objective preserved (not overridden)


def test_apply_pending_keeps_unparseable_request(tmp_path, monkeypatch):
    """A partial/corrupt request must not be dropped (avoids the write/read race)."""
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    p = tmp_path / "state" / "post_task_evolution_request.json"
    p.write_text("{partial-json", encoding="utf-8")
    assert pte.apply_pending_request(tmp_path) is False
    assert p.exists()  # retained for the next tick, not unlinked


def _apply_with_request(tmp_path, monkeypatch, backlog_id):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(json.dumps({
        "objective": "obj", "backlog_id": backlog_id, "requires_plan_review": False,
    }), encoding="utf-8")
    import supervisor.evolution_lifecycle as lifecycle
    import supervisor.state as stt
    camp: dict = {}
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(
        lifecycle,
        "start_evolution_campaign",
        lambda *a, **k: {"id": "C", "status": "active"},
    )
    monkeypatch.setattr(lifecycle, "_read_evolution_campaign", lambda: camp)
    monkeypatch.setattr(lifecycle, "_write_evolution_campaign", lambda c: camp.update(c))
    monkeypatch.setattr(stt, "load_state", lambda: {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False})
    monkeypatch.setattr(stt, "save_state", lambda s: None)

    def _fake_update_state(mutator, **_kwargs):
        # The REAL update_state reads the machine-resolved state file through its private
        # unlocked loader, so the load_state patch above never reaches it — on a machine whose
        # LIVE state carries evolution_owner_stopped=True the atomic re-check would then refuse
        # the enable and apply would return False for reasons outside this test's control.
        live = {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False}
        mutator(live)
        return live

    monkeypatch.setattr(stt, "update_state", _fake_update_state)
    ok = pte.apply_pending_request(tmp_path)
    return ok, camp


def test_v5_apply_pending_keeps_the_named_backlog_entry_as_campaign_evidence(tmp_path, monkeypatch):
    # The chooser's stated entry rides the campaign into its cycle-outcome history; the
    # authored note is never parsed to validate it and never changed by it.
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note

    address = resolve_knowledge_address(tmp_path, "improvement-backlog", "global")
    assert write_knowledge_note(address, "## Make late work resumable\nFreeform prose, no item ids.").ok
    before = address.path.read_bytes()
    for named in ("Make late work resumable", "ibl-does-not-exist"):
        ok, camp = _apply_with_request(tmp_path, monkeypatch, named)
        assert ok is True
        assert camp.get("post_task_backlog_id") == named  # evidence, not an admission decision
    assert address.path.read_bytes() == before


def test_v5_apply_pending_without_a_named_entry_links_nothing(tmp_path, monkeypatch):
    ok, camp = _apply_with_request(tmp_path, monkeypatch, "")
    assert ok is True  # the objective still applies
    assert "post_task_backlog_id" not in camp


def test_v5_apply_pending_blocked_in_light_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "post_task_evolution_request.json").write_text(
        json.dumps({"objective": "x"}), encoding="utf-8")
    import supervisor.evolution_lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "evolution_block_reason", lambda: "light mode")
    assert pte.apply_pending_request(tmp_path) is False
    # stale request dropped
    assert not (tmp_path / "state" / "post_task_evolution_request.json").exists()


def test_project_global_promotion_uses_real_maybe_promote_without_project_scope(tmp_path, monkeypatch):
    """The split Project root's canonical entry: the real chooser gate receives the run's exact
    sealed final under a globalized view (no project scope, initial text or workspace), and the
    only write is the chooser's own request — never the authored backlog."""
    import ouroboros.agent_task_pipeline as pipeline
    from ouroboros.projects_registry import bind_task_to_project, create_project

    monkeypatch.setattr("ouroboros.config.get_post_task_evolution_enabled", lambda: True)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr("ouroboros.config.get_post_task_evolution_cadence", lambda: "every_n:1")
    # As in an install: the work is bound to its Project by its id, and the view keeps that id.
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    project = create_project(tmp_path, "proj-1", name="Deck")
    bind_task_to_project(tmp_path, "task-project", project["id"], project["chat_id"], origin={"absent": "system"})
    decided = []
    monkeypatch.setattr(pte, "_decide_promotion", lambda _env, task, sealed, *_args, **_kwargs: decided.append(
        (task, sealed)) or {"promote": True, "objective": "Improve Ouroboros workspace tool feedback",
                            "requires_plan_review": True, "backlog_id": ""})
    env = types.SimpleNamespace(drive_root=tmp_path, drive_path=lambda rel: tmp_path / rel)
    sealed = {"final_result_text": "Deck shipped.", "artifact_manifest": [{"name": "deck.pdf", "size_bytes": 3,
                                                                           "status": "present"}],
              "completion_observations": {"status": "unavailable"}}

    pipeline._run_global_backlog_promotion_only(
        env, {"id": "task-project", "type": "task", "project_id": "proj-1", "text": "Project-specific request",
              "workspace_root": "/tmp/project", "workspace_mode": "external",
              "metadata": {"work_kind": "owner", "workspace_preflight": {"git": {"head": "abc"}}}},
        sealed, object())
    assert pte.maybe_promote(env, {"id": "task-project", "type": "task"}, sealed, object()) is None, "the work itself is never asked"

    [(view, seen)] = decided
    assert seen == sealed  # the run's recorded facts, whole
    assert view == {"id": "task-project", "type": "task", "source": "project_scoped_global_improvement",
                    "metadata": {"globalized_from_project_task": True, "work_kind": "owner"}}
    req = json.loads((tmp_path / "state" / "post_task_evolution_request.json").read_text(encoding="utf-8"))
    assert req["objective"] == "Improve Ouroboros workspace tool feedback" and req["origin_task_id"] == "task-project"
    assert not (tmp_path / "memory" / "knowledge").exists()


def test_task_facts_without_initial_text_names_no_reader():
    """The chooser is tool-less: a view without the initial text (the split Project root's
    globalized view) states it unavailable instead of naming a reader the chooser cannot call."""
    facts = pte._task_facts({"id": "task-project"}, None)
    assert facts.startswith("Initial text of the run: unavailable in this view.")
    assert "get_task_result" not in facts
    assert pte._task_facts({"id": "t", "text": "Do X"}, None).startswith("Initial text of the run (exact):\nDo X")


def _chooser_call(tmp_path, monkeypatch, reply=None, task=None, sealed=None):
    """One real chooser decision with its model call recorded; ``reply`` is the model's answer text."""
    calls = {}

    def fake_chat_observed(_client, **kwargs):
        calls.update(kwargs)
        return {"content": json.dumps({"promote": False, "objective": ""}) if reply is None else reply}, {}

    import ouroboros.llm_observability as obs
    monkeypatch.setattr(obs, "chat_observed", fake_chat_observed)
    env = types.SimpleNamespace(drive_root=str(tmp_path))
    return pte._decide_promotion(env, task or {"id": "t1"}, sealed, object()), calls


def test_promotion_chooser_decides_on_mains_route_at_the_evolution_effort(tmp_path, monkeypatch):
    """Picking the next evolution objective is a high-leverage decision made on Main's terms: Main's
    following route (its model and local flag), the evolution role's effort (the range's top unless
    the owner's range or the model name says otherwise) and the client's own output budget."""
    monkeypatch.setenv("OUROBOROS_MODEL", "test-provider/main-model")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_EFFORT_MIN", "low")
    monkeypatch.setenv("OUROBOROS_EFFORT_MAX", "xhigh")
    calls = _chooser_call(tmp_path, monkeypatch)[1]
    assert (calls["model"], calls["use_local"], calls["reasoning_effort"]) == ("test-provider/main-model", False, "xhigh")
    assert calls["model_role"] == "main" and "max_tokens" not in calls  # the client's default budget applies

    monkeypatch.setenv("OUROBOROS_EFFORT_MAX", "medium")  # the owner's lower top is honoured
    assert _chooser_call(tmp_path, monkeypatch)[1]["reasoning_effort"] == "medium"
    monkeypatch.setenv("OUROBOROS_EFFORT_MAX", "xhigh")
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::agy=gemini-3.1-pro-low")  # a level the model name carries wins
    assert _chooser_call(tmp_path, monkeypatch)[1]["reasoning_effort"] == "low"

    # An owner-selected local Main runs the chooser locally, where the dormant cloud model's named level is not its
    # effort: the range's top applies.
    monkeypatch.setenv("USE_LOCAL_MAIN", "true")
    local = _chooser_call(tmp_path, monkeypatch)[1]
    assert (local["use_local"], local["reasoning_effort"]) == (True, "xhigh")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL", "")  # an empty slot is the shipped Main model
    assert _chooser_call(tmp_path, monkeypatch)[1]["model"] == config.SETTINGS_DEFAULTS["OUROBOROS_MODEL"]


def test_promotion_chooser_reads_its_inputs_whole(tmp_path, monkeypatch):
    """A sealed final over 4,000 characters, a capability history over 2,000 and each objective in it over
    110 reach the chooser whole; a request the route cannot hold fails the stage visibly instead."""
    from ouroboros.task_finalization import build_sealed_final_package

    objectives = [f"Objective {n} " + "z" * 300 + f" TAIL-{n}" for n in range(8)]
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "state" / "evolution_checkpoints.jsonl").write_text("".join(
        json.dumps({"task_id": f"evo-{n}", "kind": "cycle_outcome", "cycle_outcome": "absorbed",
                    "campaign_objective": objective}) + "\n" for n, objective in enumerate(objectives)), encoding="utf-8")
    answer = "Final answer " + "y" * 9000 + " SEALED-TAIL"
    calls = _chooser_call(tmp_path, monkeypatch, task={"id": "t1", "text": "x"},
                          sealed=build_sealed_final_package({}, answer))[1]
    prompt = calls["messages"][0]["content"]
    capability = prompt.split("[SOLVE-CAPABILITY HISTORY", 1)[1].split("[PAST ATTEMPTS", 1)[0]
    assert len(capability) > 2000 and all(f"- ABSORBED: {objective}\n" in capability for objective in objectives)
    assert answer in prompt and "OMISSION NOTE" not in prompt and "truncated" not in prompt


@pytest.mark.parametrize("reply, expected", [
    ('Decision: {"promote": false, "objective": ""} - nothing now.',
     {"promote": False, "objective": "", "requires_plan_review": True, "backlog_id": ""}),
    ('{"promote": true, "objective": " Sharpen X ", "requires_plan_review": false, "backlog_id": "b1"}',
     {"promote": True, "objective": "Sharpen X", "requires_plan_review": False, "backlog_id": "b1"}),
    ('{"promote": true, "objective": "Sharpen X"}\nRationale: {"confidence": "high"}',  # text after the object
     {"promote": True, "objective": "Sharpen X", "requires_plan_review": True, "backlog_id": ""}),
    ('I weighed {b1} and {b2}. {"promote": false, "objective": ""}',  # braces in prose before it
     {"promote": False, "objective": "", "requires_plan_review": True, "backlog_id": ""}),
    ("No object here, only {prose}.", ValueError),
    ('Draft: {"promote": true, "objective": "Rewrite X"} Final: {"promote": false, "objective": ""}', ValueError),
    ('[{"promote": true, "objective": "Rewrite X"}, {"promote": false, "objective": ""}]', ValueError),
    ('{"promote": "false", "objective": "Sharpen X"}', ValueError),  # a string is not a JSON boolean
    ("Nothing here is worth a reviewed cycle.", ValueError),
    ('["promote", false]', ValueError),  # not an object
    ('{"promote": true, "objective": "   "}', ValueError),  # a promotion names its objective
    ('{"promote": true, "objective": "Sharpen X", "requires_plan_review": "no"}', ValueError),
])
def test_promotion_chooser_reads_only_a_typed_decision(tmp_path, monkeypatch, reply, expected):
    """The one decision object is found in surrounding text, braces in it included, then read strictly (two decisions
    raise): anything but a
    typed decision raises, so the post-task stage records ``promotion_failed`` instead of an abstention (or a yes)."""
    if expected is ValueError:
        with pytest.raises(ValueError):
            _chooser_call(tmp_path, monkeypatch, reply)
    else:
        assert _chooser_call(tmp_path, monkeypatch, reply)[0] == expected


@pytest.mark.parametrize("missing", ["evolution_owner_stopped", "evolution_mode_enabled", "owner_chat_id"])
def test_apply_pending_preserves_request_while_control_is_unknown(tmp_path, monkeypatch, missing):
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    from supervisor import evolution_lifecycle, state
    request = tmp_path / "state/post_task_evolution_request.json"
    request.parent.mkdir()
    request.write_text(json.dumps({"objective": "improve"}))
    values = {"owner_chat_id": 7, "evolution_mode_enabled": False, "evolution_owner_stopped": False}
    values.pop(missing)
    monkeypatch.setattr(state, "load_state", lambda: values)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(evolution_lifecycle, "start_evolution_campaign", lambda *_a, **_k: pytest.fail("unknown cannot start"))
    assert pte.apply_pending_request(tmp_path) is False
    assert request.exists()
