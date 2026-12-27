"""Tests for live model_wait waking across slot roles, deferred rounds, and API connections."""
from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace

from ouroboros import config, model_wait, route_choice
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_claudexor import ClaudexorModelError


def _quota_error(model: str = "claudexor::codex=gpt-6.1-terra") -> ClaudexorModelError:
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota spent",
         "context": {"resetsAt": "2026-12-10T07:31:00Z"}},
        route={"source": "codex", "requestedModel": "gpt-6.1-terra"},
    )
    err.status_code = 429
    err.reset_at = "2026-12-10T07:31:00Z"
    return err


class _StubLLM:
    def claudexor_model_sources(self, **_kwargs):
        return {"sources": [{"id": "codex", "credentialHarness": "codex"}]}

    def claudexor_model_catalog(self, *_args, **_kwargs):
        return {"source": "codex", "models": []}


def _waiter(tmp_path, *, tool_ctx=None):
    rows: dict = {}

    def mutate(wait_id, transform):
        updated = transform(rows.get(wait_id))
        if updated is None:
            rows.pop(wait_id, None)
            return {}
        rows[wait_id] = updated
        return updated

    w = model_wait.TaskModelWait(
        drive_root=tmp_path,
        task={"id": "task-wait-1", "chat_id": 1},
        event_queue=queue.Queue(),
        worker_slot_held=True,
        row_mutator=mutate,
        rows_reader=lambda: dict(rows),
    )
    w.tool_context = tool_ctx
    return w


def test_helper_slot_role_wakes_and_rebinds_in_place_on_settings_change(tmp_path, monkeypatch):
    """Safety/Light parked in model_wait must wake within one poll when Light moves in Settings."""
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.02)
    monkeypatch.setenv("OUROBOROS_MODEL", "anthropic/claude-opus-5.5")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "claudexor::codex=gpt-6.1-terra")
    monkeypatch.delenv("OUROBOROS_MODEL_SAFETY", raising=False)

    waiter = _waiter(tmp_path)
    out = {}

    def run_wait():
        out["result"] = waiter.wait(
            _StubLLM(),
            _quota_error(),
            {
                "model": "claudexor::codex=gpt-6.1-terra",
                "model_role": "safety",
                "use_local": False,
                "model_account_override": "old-codex-acct",
                "processing_preference": "standard",
                "response_format": {"type": "json_object"},
            },
        )

    t = threading.Thread(target=run_wait, daemon=True)
    t.start()
    time.sleep(0.06)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai/gpt-6.1-terra")
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert out["result"]["model"] == "openai/gpt-6.1-terra"
    assert out["result"]["use_local"] is False
    assert out["result"]["model_account_override"] == ""
    assert out["result"]["response_format"] == {"type": "json_object"}
    assert "safety" not in waiter.overrides  # keeps following future Settings edits


def test_passive_helper_rebind_preserves_an_explicit_response_format(tmp_path, monkeypatch):
    """A move of the Settings slot is not permission to drop the caller's requested format."""
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.02)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai/gpt-6.1-terra")
    monkeypatch.delenv("OUROBOROS_MODEL_SAFETY", raising=False)

    waiter = _waiter(tmp_path)
    out = {}

    def run_wait():
        out["result"] = waiter.wait(
            _StubLLM(),
            ConnectionUnavailable("openai", "disabled"),
            {
                "model": "openai/gpt-6.1-terra",
                "model_role": "safety",
                "use_local": False,
                "response_format": {"type": "json_object"},
            },
        )

    t = threading.Thread(target=run_wait, daemon=True)
    t.start()
    time.sleep(0.06)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "claudexor::claude=claude-opus-5-5")
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert out["result"]["model"] == "claudexor::claude=claude-opus-5-5"
    assert out["result"]["response_format"] == {"type": "json_object"}


def test_resource_deferral_ask_owner_preserves_owner_model_wake_and_wakes_on_fallback_edit(tmp_path, monkeypatch):
    """Bug 1B: deferred Main round waits (after fallback walk) must wake on Main move OR fallback edit."""
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.02)
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=gpt-6.1-terra")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "claudexor::codex=gpt-6.2-astra")

    tool_ctx = SimpleNamespace(
        route_choice=route_choice.following("main"),
        active_model="claudexor::codex=gpt-6.1-terra",
        active_use_local=False,
        _route_binding=("claudexor::codex=gpt-6.1-terra", False),
        _loop_mailbox_seen_ids=set(),
        _owner_model_applied_id=None,
        task_id="task-wait-1",
        drive_root=tmp_path,
        budget_drive_root=tmp_path,
    )
    waiter = _waiter(tmp_path, tool_ctx=tool_ctx)

    # Retain while register_reprepare(owner_model_wake=True) is active, then exit scope (exactly like loop_model_call).
    with waiter.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        with waiter.defer_resource_wait("main") as deferral:
            deferral.retain(_StubLLM(), _quota_error(), {
                "model": "claudexor::codex=gpt-6.1-terra",
                "model_role": "main",
                "use_local": False,
            })

    # Outside register_reprepare scope: edit OUROBOROS_MODEL_FALLBACKS and verify ask_owner interrupts with route_moved.
    raised = []

    def run_ask():
        try:
            deferral.ask_owner(waiter)
        except model_wait.ModelWaitInterrupted as exc:
            raised.append(exc)

    t = threading.Thread(target=run_ask, daemon=True)
    t.start()
    time.sleep(0.06)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "anthropic/claude-opus-5.5")
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert len(raised) == 1 and raised[0].control_reason == route_choice.ROUTE_MOVED_WAKE

    # Also verify moving Main wakes ask_owner.
    raised.clear()
    t2 = threading.Thread(target=run_ask, daemon=True)
    t2.start()
    time.sleep(0.06)
    monkeypatch.setenv("OUROBOROS_MODEL", "anthropic/claude-opus-5.5")
    t2.join(timeout=2.0)
    assert not t2.is_alive()
    assert len(raised) == 1 and raised[0].control_reason == route_choice.ROUTE_MOVED_WAKE


def test_explicit_lead_and_reviewer_do_not_move_on_main_edit_but_wake_on_connection_repair(tmp_path, monkeypatch):
    """Coincidence trap + BIBLE P3: lead/reviewer with same model as Main never change model, but wake on key repair."""
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.02)
    monkeypatch.setenv("OUROBOROS_MODEL", "openrouter@work::anthropic/claude-opus-5.5")
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", '[{"kind":"openrouter","name":"work","label":"Work","enabled":false,"api_key":"sk-or-test"}]')

    for role in ("lead", "reviewer:slot-1"):
        waiter = _waiter(tmp_path)
        cancel = threading.Event()
        out = {}

        def run_wait(w=waiter, r=role, c=cancel, holder=out):
            try:
                holder["result"] = w.wait(
                    _StubLLM(),
                    ConnectionUnavailable("openrouter@work", "disabled"),
                    {"model": "openrouter@work::anthropic/claude-opus-5.5", "model_role": r, "use_local": False,
                     "model_poll_control": lambda: "cancelled" if c.is_set() else None},
                )
            except model_wait.ModelWaitInterrupted as exc:
                holder["interrupted"] = exc.reason

        # 1. Changing OUROBOROS_MODEL must NOT wake lead or reviewer:* even though the model string matched Main.
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", '[{"kind":"openrouter","name":"work","label":"Work","enabled":false,"api_key":"sk-or-test"}]')
        t = threading.Thread(target=run_wait, daemon=True)
        t.start()
        time.sleep(0.06)
        monkeypatch.setenv("OUROBOROS_MODEL", "anthropic/claude-sonnet-5")
        time.sleep(0.08)
        assert t.is_alive(), f"{role} should NOT wake when Main changes"

        # 2. Re-enabling the connection DOES wake lead and reviewer:* on the EXACT same model.
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", '[{"kind":"openrouter","name":"work","label":"Work","enabled":true,"api_key":"sk-or-test"}]')
        t.join(timeout=2.0)
        assert not t.is_alive(), f"{role} should wake when its connection is re-enabled"
        assert out["result"]["model"] == "openrouter@work::anthropic/claude-opus-5.5"
        assert "interrupted" not in out


def test_standin_light_helper_does_not_spuriously_wake_and_local_model_not_watched_as_openrouter(tmp_path, monkeypatch):
    """Stand-in route waits until Settings moves; bare local GGUF filename never triggers API connection watch."""
    monkeypatch.setenv("OUROBOROS_MODEL", "anthropic/claude-opus-5.5")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "claudexor::codex=gpt-6.1-terra")

    waiter = _waiter(tmp_path)
    # Stand-in: call runs on anthropic/claude-opus-5.5 while Light slot is codex. No spurious change at entry!
    state = route_choice.wait_watch_entry(waiter, "light", "anthropic/claude-opus-5.5", False, round_wake=False)
    assert route_choice.wait_watch_change(waiter, state) == ("", None)

    # Local GGUF model: connection_entry must be None (never misparsed as openrouter).
    local_state = route_choice.wait_watch_entry(waiter, "lead", "Qwen3-32B-Q4_K_M.gguf", True, round_wake=False)
    assert local_state["connection_entry"] is None
    assert route_choice.wait_watch_change(waiter, local_state) == ("", None)


def test_direct_round_wait_wakes_on_fallback_added_from_empty_and_fallback_key_repair(tmp_path, monkeypatch):
    """Adding a fallback from empty (after_fallback_walk=False) or repairing a fallback's API key wakes a round wait."""
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=gpt-6.2-astra")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    waiter = _waiter(tmp_path)
    waiter.tool_context = SimpleNamespace(
        route_choice=route_choice.following("main"), exact_model_route=False, route_wait_on_primary=False,
    )

    # 1. Empty fallback chain at wait entry (after_fallback_walk=False) -> adding a fallback wakes!
    state = route_choice.wait_watch_entry(
        waiter, "main", "claudexor::codex=gpt-6.2-astra", False, round_wake=True, after_fallback_walk=False,
    )
    assert route_choice.wait_watch_change(waiter, state) == ("", None)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openrouter@work::anthropic/claude-opus-5.5")
    assert route_choice.wait_watch_change(waiter, state) == (route_choice.ROUTE_MOVED_WAKE, None)

    # 2. Existing fallback whose API connection is disabled -> re-enabling the fallback's key wakes!
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", '[{"kind":"openrouter","name":"work","label":"Work","enabled":false,"api_key":"sk-or-test"}]')
    state2 = route_choice.wait_watch_entry(
        waiter, "main", "claudexor::codex=gpt-6.2-astra", False, round_wake=True, after_fallback_walk=True,
    )
    assert route_choice.wait_watch_change(waiter, state2) == ("", None)
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", '[{"kind":"openrouter","name":"work","label":"Work","enabled":true,"api_key":"sk-or-test"}]')
    assert route_choice.wait_watch_change(waiter, state2) == (route_choice.ROUTE_MOVED_WAKE, None)


def test_helper_slot_wait_does_not_crash_on_empty_slot_binding(tmp_path, monkeypatch):
    """A helper wait (round_wake=False) must never pass () to apply_wait_rebind when _slot_role_binding returns ();
    it stays waiting until the slot holds a sendable route, then rebinds cleanly."""
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.02)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "claudexor::codex=gpt-6.1-terra")
    monkeypatch.delenv("OUROBOROS_MODEL_SAFETY", raising=False)

    waiter = _waiter(tmp_path)
    state = route_choice.wait_watch_entry(waiter, "safety", "claudexor::codex=gpt-6.1-terra", False, round_wake=False)
    monkeypatch.setattr(route_choice, "_slot_role_binding", lambda _role: ())
    assert route_choice.wait_watch_change(waiter, state) == ("", None)

    # Full wait loop: survives an empty binding transition and wakes once a valid route appears.
    readings = iter([("claudexor::codex=gpt-6.1-terra", False, ""), (), (), ("openai/gpt-6.1-terra", False, "")])
    last = ("openai/gpt-6.1-terra", False, "")
    monkeypatch.setattr(route_choice, "_slot_role_binding", lambda _role: next(readings, last))
    rebound = waiter.wait(_StubLLM(), _quota_error(), {
        "model": "claudexor::codex=gpt-6.1-terra", "model_role": "safety", "use_local": False,
    })
    assert rebound["model"] == "openai/gpt-6.1-terra" and rebound["use_local"] is False
