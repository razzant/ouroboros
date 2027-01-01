"""The discriminated route of running work (``route_choice``): following its role, or the task's own.

Provider-free: the loop's round boundary, ``switch_model``, the continuation serializer/restorer and the
nanny's inherited cognition run on real contexts; only the context-fit rebind is stubbed. r2_astra's
"most likely one-PR failure": Main=A, Light=B; an explicit switch to B; save Main=B; checkpoint and
resume; save Main=C: the explicit choice stays B for the parent and its inherited nanny, the following
case moves to C, a configured API child keeps its row, and exactly one notice names each actual change.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop_mod
from ouroboros import config, owner_wait, route_choice
from ouroboros.loop_routes import _apply_round_route_overrides
from ouroboros.tools.control_runtime import _switch_model
from ouroboros.tools.registry import ToolRegistry
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated, sealed root

A, B, C, D = "openai::a", "openai::b", "openai::c", "openai::d"


def _document(main, light=B, **extra):
    return {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": light, "OUROBOROS_MODEL_FALLBACKS": "",
            "OPENAI_API_KEY": "key", "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": ""}), **extra}


@pytest.mark.parametrize("carried_model", [None, B])
@pytest.mark.parametrize("local", [False, True])
def test_open_route_uses_locality_only_beside_a_carried_model(carried_model, local):
    save_owner(_document(A, USE_LOCAL_MAIN=not local))
    ctx = SimpleNamespace(task_model_override=carried_model, task_use_local_override=local)
    model, use_local, choice = route_choice.open_route(ctx, None)
    assert (model, use_local) == ((B, local) if carried_model else (A, not local))
    assert choice == (route_choice.explicit("task_argument") if carried_model else route_choice.following("main"))


@pytest.fixture
def stubbed_rebind(monkeypatch):
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))


LLM = SimpleNamespace(default_model=lambda: config.runtime_setting("OUROBOROS_MODEL"))


def _turn(tmp_path, metadata=None):
    """A fresh turn as the loop opens it: real ToolContext, the turn's primary and route choice recorded."""
    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = tools._ctx
    ctx.task_id, ctx.task_attempt, ctx.task_metadata = "t-1", 1, dict(metadata or {})
    route_choice.bind_task_route(ctx, ctx.task_metadata, presence=False)
    loop_mod._reset_turn_state(ctx)
    model, _effort, use_local, *_rest = loop_mod._initial_round_route(ctx, LLM, "medium")
    ctx.active_model, ctx.active_use_local, ctx.active_effort = model, use_local, "medium"
    return tools, ctx


def _round(tools, ctx, messages):
    """One round boundary; returns ``(acting binding, the settings notice this round carries or "")``."""
    model, use_local, _effort, _plan, _mode = _apply_round_route_overrides(
        ctx, tools, messages, (ctx.active_model, ctx.active_use_local, ctx.active_effort), "plan", "max", "max", [], llm=LLM)
    ctx.active_model, ctx.active_use_local = model, use_local
    notice, ctx._route_facts_pending = str(getattr(ctx, "_route_facts_pending", "") or ""), ""  # consumed by the call
    return (model, use_local), notice


def _resume(tmp_path, ctx, messages, metadata=None):
    """Checkpoint through the one serializer, JSON round-trip, restore into a fresh turn."""
    state = json.loads(json.dumps(owner_wait.continuation_state(ctx, messages, {}, {}, 3, [], set())))
    tools, fresh = _turn(tmp_path, metadata)
    owner_wait.restore_continuation_state(tools, state, messages, {}, {}, set())
    return tools, fresh, state


def _nanny(parent_ctx, leaf_id="session-leaf"):
    """A nanny scheduled by ``parent_ctx`` for an agent-session leaf: its frozen cognition and task metadata."""
    from ouroboros.supervisor_route import _inherited_cognition

    cognitive = _inherited_cognition(parent_ctx, config.load_settings())
    metadata = {"delegation_role": "subagent", "model": cognitive["model"], "use_local_model": cognitive["use_local_model"],
                "configured_subagent": {"selected_subagent_id": leaf_id, "route": {"kind": "agent_session", "target_id": "claude"}},
                "parent_cognitive_route": cognitive}
    return cognitive, metadata


def test_explicit_choices_stay_while_following_work_moves_with_settings(tmp_path, stubbed_rebind):
    save_owner(_document(A))
    messages = [{"role": "user", "content": "go"}]
    tools, ctx = _turn(tmp_path)
    assert (ctx.active_model, ctx.route_choice, ctx.primary_route["model"]) == (A, route_choice.following("main"), A)
    assert _round(tools, ctx, messages) == ((A, False), "")

    assert _switch_model(ctx, model=B).startswith("OK:")  # the mind's own departure to Light's model
    assert _round(tools, ctx, messages) == ((B, False), "") and ctx.route_choice == route_choice.explicit("switch_model")
    save_owner(_document(B))  # Main becomes the model the mind chose: still the mind's choice
    assert _round(tools, ctx, messages) == ((B, False), "")

    tools2, ctx2, state = _resume(tmp_path, ctx, messages)
    assert state["route"]["route_choice"] == route_choice.explicit("switch_model") and ctx2.active_model == B
    save_owner(_document(C))
    binding, notice = _round(tools2, ctx2, messages)
    assert binding == (B, False) and notice == "" and ctx2.route_choice == route_choice.explicit("switch_model")
    assert ctx2.primary_route["model"] == C  # the primary is a reference to Main, read at the boundary

    nanny_cognition, nanny_metadata = _nanny(ctx2)
    assert nanny_cognition["chosen_by"] == "parent_switch" and nanny_cognition["model"] == B
    _tools, nanny = _turn(tmp_path, nanny_metadata)
    assert nanny.task_model_override == B and nanny.route_choice == route_choice.explicit("switch_model")
    save_owner(_document(D))
    assert nanny.active_model == B and _round(_tools, nanny, messages) == ((B, False), "")

    assert "primary route" in _switch_model(ctx2, primary="return")  # back to the CURRENT Main
    assert ctx2.route_choice == route_choice.following("main")
    assert _round(tools2, ctx2, messages) == ((D, False), "")  # the mind's own act names its reason: no settings notice
    save_owner(_document(C))
    binding, notice = _round(tools2, ctx2, messages)
    assert binding == (C, False) and notice.startswith("[ROUTE FACTS] Main changed in Settings: openai::d → openai::c")


def test_following_work_and_its_nanny_move_once_per_change_while_an_api_child_keeps_its_row(tmp_path, stubbed_rebind):
    save_owner(_document(A))
    messages = [{"role": "user", "content": "go"}]
    tools, ctx = _turn(tmp_path)
    save_owner(_document(C))
    binding, notice = _round(tools, ctx, messages)
    assert binding == (C, False) and "Main changed in Settings: openai::a → openai::c" in notice
    assert ctx.primary_route["model"] == C
    assert _round(tools, ctx, messages) == ((C, False), "")  # one notice per actual change
    handovers = ctx._accumulated_usage.get("authoring_handovers") if isinstance(getattr(ctx, "_accumulated_usage", None), dict) else None
    assert handovers is None or [row["reason"] for row in handovers] == ["settings_change"]

    nanny_cognition, nanny_metadata = _nanny(ctx)
    assert (nanny_cognition["chosen_by"], nanny_cognition["follows_role"]) == ("inherited", "main")
    nanny_tools, nanny = _turn(tmp_path, nanny_metadata)
    assert nanny.task_model_override is None and nanny.route_choice == route_choice.following("main")
    assert nanny.active_model == C and nanny.primary_route["role"] == "subagent:session-leaf"
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option, task_model_binding

    accounts = {MODEL_ACCOUNTS_KEY: json.dumps({"main": "pinned-account"})}
    for next_main, expected_pin in (("claudexor::codex=gpt-5.6-sol", "pinned-account"), (D, "")):
        save_owner(_document(next_main, **accounts))
        binding, notice = _round(nanny_tools, nanny, messages)
        assert binding == (next_main, False) and "Main changed in Settings" in notice
        assert model_role_option(MODEL_ACCOUNTS_KEY, "main") == "pinned-account"
        assert task_model_binding({"task_metadata": nanny.task_metadata}) == ("subagent:session-leaf", expected_pin)
        assert _round(nanny_tools, nanny, messages) == ((next_main, False), "")

    tools3, ctx3, _state = _resume(tmp_path, ctx, messages)  # a cold resume rejoins the current Main with one notice
    assert ctx3.active_model == C and ctx3.route_choice == route_choice.following("main")
    binding, notice = _round(tools3, ctx3, messages)
    assert binding == (D, False) and "openai::c → openai::d" in notice

    api_metadata = {"delegation_role": "subagent", "model": "openai::row", "use_local_model": False,
                    "configured_subagent": {"selected_subagent_id": "row", "route": {"kind": "api_model", "target_id": "openai::row"}}}
    api_tools, api_child = _turn(tmp_path, api_metadata)
    assert api_child.route_choice == route_choice.explicit("configured_row") and api_child.active_model == "openai::row"
    save_owner(_document(A))
    assert _round(api_tools, api_child, messages) == (("openai::row", False), "")


def test_a_legacy_checkpoint_is_classified_by_its_explicit_carriers(tmp_path):
    def classify(route=None, *, context_model_role="", override=None, metadata=None, waiter_overrides=None):
        ctx = SimpleNamespace(task_metadata=metadata or {}, primary_route=(route or {}).get("primary_route"),
                              model_wait_context=SimpleNamespace(overrides=waiter_overrides or {}),
                              task_model_override=override)
        return route_choice.classify_legacy(ctx, {"route": route or {}, "context_model_role": context_model_role})

    primary = {"model": A, "use_local": False, "role": "main"}
    assert classify() == route_choice.following("main")  # pre-primary_route checkpoint, no carrier
    assert classify({"primary_route": primary, "active_model": A, "active_use_local": False}) == route_choice.following("main")
    assert classify({"primary_route": primary, "active_model": B, "active_use_local": False}) == route_choice.explicit("switch_model")
    assert classify({"primary_route": primary, "active_model": A, "active_use_local": True}) == route_choice.explicit("switch_model")
    assert classify({"primary_route": primary, "active_model": A, "active_use_local": False,
                     "active_model_override": B}) == route_choice.explicit("switch_model")
    assert classify({"primary_route": primary, "active_model": A, "active_use_local": False},
                    context_model_role="fallback:0") == route_choice.explicit("fallback")
    assert classify({"primary_route": primary, "active_model": A, "active_use_local": False},
                    waiter_overrides={"main": {"model_account_override": "acct"}}) == route_choice.explicit("wait_card")
    assert classify({"primary_route": primary, "active_model": A, "active_use_local": False},
                    override="openai::row") == route_choice.explicit("task_argument")
    wake = {"model": "consc/model", "use_local": False, "role": "consciousness"}
    assert classify({"primary_route": wake, "active_model": "consc/model", "active_use_local": False}) == route_choice.following("consciousness")
    saved = {"route": {"route_choice": route_choice.explicit("fallback")}}
    assert route_choice.restored_choice(SimpleNamespace(), saved) == route_choice.explicit("fallback")


def test_a_consciousness_wake_resolves_its_slot_per_call_instead_of_copying_it(tmp_path, stubbed_rebind):
    save_owner(_document(A, OUROBOROS_MODEL_CONSCIOUSNESS="openai::consc"))
    messages = [{"role": "user", "content": "wake"}]
    tools, ctx = _turn(tmp_path, {"model_role": "consciousness"})
    assert ctx.task_model_override is None and ctx.route_choice == route_choice.following("consciousness")
    assert (ctx.active_model, ctx.primary_route) == ("openai::consc", {"model": "openai::consc", "use_local": False, "role": "consciousness"})
    save_owner(_document(A, OUROBOROS_MODEL_CONSCIOUSNESS="openai::deeper"))
    binding, notice = _round(tools, ctx, messages)
    assert binding == ("openai::deeper", False) and notice.startswith("[ROUTE FACTS] Consciousness changed in Settings")
    save_owner(_document(C, OUROBOROS_MODEL_CONSCIOUSNESS=""))  # an empty slot is Main (В25=B), read when the call opens
    assert _round(tools, ctx, messages)[0] == (C, False)
    save_owner(_document(C, OUROBOROS_MODEL_CONSCIOUSNESS="", USE_LOCAL_CONSCIOUSNESS=True))
    assert _round(tools, ctx, messages)[0] == (C, True)  # the slot's own local flag still decides
    assert ctx.primary_route == {"model": C, "use_local": True, "role": "consciousness"}


@pytest.mark.parametrize("source", ["owner", "owner_words", "room", "main"])
def test_owner_primary_stays_and_follower_moves_at_next_round(tmp_path, stubbed_rebind, source):
    save_owner(_document(A))
    lead = {"source": "main"} if source == "main" else {"source": source, "model": B, "use_local": False}
    tools, ctx = _turn(tmp_path, {"lead": lead})
    save_owner(_document(C))
    route, notice = _round(tools, ctx, [])
    assert route == (C if source == "main" else B, False)
    assert bool(notice) is (source == "main")
    expected = route_choice.following("main") if source == "main" else route_choice.explicit(source)
    assert ctx.route_choice == expected
    # Restart/Resume preserves the admitted primary and the route classification.
    restored_tools, restored, _state = _resume(tmp_path, ctx, [], {"lead": lead})
    save_owner(_document(D))
    assert _round(restored_tools, restored, [])[0] == (D if source == "main" else B, False)
    assert restored.route_choice == expected


@pytest.mark.parametrize("source", ["owner", "main"])
def test_primary_answer_after_fallback_walk_rejoins_its_own_choice(tmp_path, stubbed_rebind, monkeypatch, source):
    from ouroboros.loop_model_call import _run_cross_model_fallback_chain

    save_owner(_document(A, OUROBOROS_MODEL_FALLBACKS=D))
    lead = {"source": "main"} if source == "main" else {"source": source, "model": B, "use_local": False}
    tools, ctx = _turn(tmp_path, {"lead": lead})
    calls = []
    def answer(call):
        calls.append((call.active_model, call.model_role))
        return {"role": "assistant", "content": "answer"}, 0.0, "max"
    monkeypatch.setattr(loop_mod, "_call_round_model", answer)
    messages = [{"role": "user", "content": "go"}]
    def walk(model):
        result = _run_cross_model_fallback_chain(
            llm=LLM, ctx=ctx, tools=tools, messages=messages, active_model=model, active_use_local=False,
            tool_schemas=[], active_effort="medium", max_retries=1, drive_logs=tmp_path / "logs",
            task_id=ctx.task_id, round_idx=1, event_queue=None, accumulated_usage={"_last_llm_error_kind": "bad_request"},
            task_type="task", emit_progress=lambda *_a, **_kw: None, context_fit_plan=None, active_context_mode="max")
        assert result[0]["content"] == "answer"
        return result[1]
    primary = A if source == "main" else B
    assert walk(primary) == D and ctx.route_choice == route_choice.explicit("fallback")
    assert walk(D) == primary
    assert calls == [(D, "fallback:0"), (primary, "main" if source == "main" else "lead")]
    assert ctx.route_choice == (route_choice.following("main") if source == "main" else route_choice.explicit("owner"))
    assert ctx.primary_route["model"] == primary


def test_saved_blank_settings_rejects_abandoned_api_primary_while_absent_settings_skips(tmp_path, monkeypatch):
    """A saved settings.json with blank Main and blank Consciousness resolves to the factory default Main route
    and must reject an abandoned API primary in prepare_primary_trial; only absent settings with unset env skips."""
    from ouroboros import lead_fact, model_wait

    for key in ("OUROBOROS_MODEL", "USE_LOCAL_MAIN", "OUROBOROS_MODEL_CONSCIOUSNESS", "USE_LOCAL_CONSCIOUSNESS"):
        monkeypatch.delenv(key, raising=False)
    missing = tmp_path / "absent-settings.json"
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(missing))
    monkeypatch.setattr(config, "SETTINGS_PATH", missing)
    owner = SimpleNamespace(overrides={})
    ctx = SimpleNamespace(
        task_id="t-consc-blank", task_metadata={"model_role": "consciousness"},
        route_choice=route_choice.explicit("fallback"),
        _opening_route_choice=route_choice.following("consciousness"),
    )
    # 1. Working synthetic case: no settings.json on disk and unset env -> None (skip validation).
    assert route_choice.route_settings_view() is route_choice._ABSENT
    with route_choice.live_route_scope():
        assert lead_fact._configured_following_primary("consciousness") is None
    assert lead_fact.prepare_primary_trial(ctx, "consciousness", "openai::old-consc", False, True, None, owner) == (None, None)
    # 2. Blocked real-install case: saved settings.json with blank Main and cleared Consciousness -> factory default.
    save_owner(_document("", OUROBOROS_MODEL_CONSCIOUSNESS=""))
    assert route_choice.route_settings_view() is not route_choice._ABSENT
    with route_choice.live_route_scope():
        assert lead_fact._configured_following_primary("consciousness") == route_choice.following_route("consciousness")
    with pytest.raises(model_wait.ModelWaitInterrupted) as err:
        lead_fact.prepare_primary_trial(ctx, "consciousness", "openai::old-consc", False, True, None, owner)
    assert err.value.control_reason == route_choice.ROUTE_MOVED_WAKE


@pytest.mark.parametrize("departure", ["switch_model", "wait_card"])
def test_departed_switch_model_and_wait_card_refresh_following_primary_on_settings_move(tmp_path, monkeypatch, departure):
    """When a Settings-following task temporarily departed via switch_model or wait_card and Main moved A -> C,
    live_primary_candidate refreshes stale primary A to C and named_route_binding rejects stale A's foreign account;
    explicit owner primaries and unset route_choice stay untouched."""
    from ouroboros import lead_fact

    sub_a = "claudexor::codex=model-a"
    sub_c = "claudexor::codex=model-c"
    save_owner(_document(sub_c, OUROBOROS_MODEL_ACCOUNTS=json.dumps({"main": "acct-c"})))
    # 1. Departed following task refreshes primary A -> C and rejects A's foreign account.
    ctx_dep = SimpleNamespace(
        task_id=f"t-dep-{departure}", task_metadata={},
        route_choice=route_choice.explicit(departure),
        _opening_route_choice=route_choice.following("main"),
        primary_route={"model": sub_a, "use_local": False, "role": "main"},
        active_model=B, active_use_local=False,
    )
    prim = dict(ctx_dep.primary_route)
    assert lead_fact.live_primary_candidate(ctx_dep, prim) == (sub_c, "main", False, True)
    assert prim["model"] == sub_c
    # Stale primary A is rejected as foreign against Main's live slot C.
    assert lead_fact.named_route_binding(sub_a, False, "main", tool_ctx=ctx_dep) == (sub_a, False, None)
    # 2. Control: explicit owner-chosen primary and synthetic route_choice=None keep primary A untouched.
    for rc, opening in ((route_choice.explicit("owner"), route_choice.explicit("owner")), (None, None)):
        ctx_keep = SimpleNamespace(
            task_id="t-keep", task_metadata={}, route_choice=rc, _opening_route_choice=opening,
            primary_route={"model": sub_a, "use_local": False, "role": "main"},
            active_model=B, active_use_local=False,
        )
        prim_keep = dict(ctx_keep.primary_route)
        assert lead_fact.live_primary_candidate(ctx_keep, prim_keep) == (sub_a, "main", False, True)
        assert prim_keep["model"] == sub_a


@pytest.mark.parametrize("departure", ["switch_model", "wait_card"])
def test_departed_task_does_not_retry_fallback_row_on_the_same_auto_model(tmp_path, monkeypatch, departure):
    """#6947: a Settings-following task that departed via ``switch_model``/``wait_card`` to B (same engine as
    Main A, both Auto) with ``fallback:0`` also B (Auto) must not try B a second time in the fallback walk.
    The departure branch keys the active B against Main's live slot A (a foreign ``None``), while the
    ``fallback:0`` row keys B as Auto (``""``); with no pin of its own to refuse, the active route stays Auto
    and one route. The returning primary remains a candidate, and a ``fallback:0`` on another pinned account
    stays a distinct candidate."""
    from ouroboros import lead_fact, loop_routes

    sub_a = "claudexor::codex=model-a"
    sub_b = "claudexor::codex=model-b"
    save_owner({"OUROBOROS_MODEL": sub_a, "OUROBOROS_MODEL_LIGHT": sub_b,
                "OUROBOROS_MODEL_FALLBACKS": sub_b, "OPENAI_API_KEY": "key",
                "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": ""})})
    # The task opened following Main: ``opening_choice`` derives ``following("main")`` from the primary's
    # role (``_opening_route_choice`` is not read), then it departed via the tested source to B.
    ctx = SimpleNamespace(
        task_id=f"t-6947-{departure}", task_metadata={},
        route_choice=route_choice.explicit(departure),
        primary_route={"model": sub_a, "use_local": False, "role": "main"},
        active_model=sub_b, active_use_local=False,
    )
    # B carries no pin of its own here: the foreign-account refusal must not replace its Auto with ``None``.
    assert lead_fact.named_route_binding(sub_b, False, "main", tool_ctx=ctx) == (sub_b, False, "")
    # The walk offers the returning primary only: ``fallback:0`` (B, Auto) deduplicates against the active B.
    assert loop_routes.fallback_candidates(ctx, sub_b, False, "main", None) == [(sub_a, "main", False, True)]


def test_departed_task_keeps_a_pinned_fallback_row_distinct_from_the_auto_active_model(tmp_path, monkeypatch):
    """#6947 control: with ``fallback:0`` on another pinned account, B is a distinct binding from the active
    Auto B and stays a candidate; a foreign pin on the active route still refuses (``None``) as before."""
    from ouroboros import lead_fact, loop_routes

    sub_a = "claudexor::codex=model-a"
    sub_b = "claudexor::codex=model-b"
    save_owner({"OUROBOROS_MODEL": sub_a, "OUROBOROS_MODEL_LIGHT": sub_b,
                "OUROBOROS_MODEL_FALLBACKS": sub_b, "OPENAI_API_KEY": "key",
                "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "", "fallback": ["acct-b"]})})
    ctx = SimpleNamespace(
        task_id="t-6947-pinned", task_metadata={},
        route_choice=route_choice.explicit("switch_model"),
        primary_route={"model": sub_a, "use_local": False, "role": "main"},
        active_model=sub_b, active_use_local=False,
    )
    # The pinned fallback row is another binding: it stays a candidate beside the returning primary.
    assert loop_routes.fallback_candidates(ctx, sub_b, False, "main", None) == [
        (sub_a, "main", False, True), (sub_b, "fallback:0", False, False)]
    # A stale primary against Main's live slot still refuses its foreign account when one is authored.
    save_owner({"OUROBOROS_MODEL": sub_a, "OUROBOROS_MODEL_LIGHT": sub_b,
                "OUROBOROS_MODEL_FALLBACKS": sub_b, "OPENAI_API_KEY": "key",
                "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "acct-main", "fallback": ["acct-b"]})})
    assert lead_fact.named_route_binding("claudexor::codex=model-old", False, "main", tool_ctx=ctx) == (
        "claudexor::codex=model-old", False, None)
