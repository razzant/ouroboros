"""The triad pack's cold-start density rung (owner decision 2026-09-05, answer 1 = A).

The commit gate's triad pack gets the SAME cold-start tokenizer-density rung
(``capability_evidence.cold_start_density_probe``) at the pre-dispatch admission
seam (``review_admission``). Scope review delivers by retrieval and assembles no
pack, so it has no size refusal to probe before:

- triad fit: the rung runs before the degradation ladder, on every overflowing
  cold slot, once per slot, and never without a ctx (no drive root to record a
  witness on);
- a fresh exact-model witness -> no probe, the existing refusal path unchanged;
- a probe the paid ledger refuses -> typed disclosure (review event), the
  existing refusal path, no crash;
- a pack that fits -> no probe (never on every commit).
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

from ouroboros import capability_evidence as ce
from ouroboros.capability_evidence import DENSITY_PROBE_MAX_TOKENS
from ouroboros.density_identity import target_scope
from ouroboros.reviewer_window import SizedWindow
from ouroboros.tools import review_admission as admission
from ouroboros.tools.review_helpers import DENSITY_PROBE_SAMPLE_CHARS
from ouroboros.usage_accounting import BudgetExceeded


@pytest.fixture
def drive(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    (root / "state").mkdir(parents=True)
    # Both pack sizing and its physical-attempt witness are on the canonical drive.
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    ce._DENSITY_MEMO.clear()
    return root


def _probe_chat(calls: list, density: float = 0.9):
    def chat(llm, **kwargs):
        calls.append(kwargs)
        return _CountingTransport(ce.canonical_evidence_root(), transient_first=False, density=density).chat(**kwargs)
    return chat


def _scope(model):
    return target_scope({"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "resolved_model": model})


# --- triad fit -----------------------------------------------------------------

def _triad_env(monkeypatch, prefix_tokens: int, *, local_scope=""):
    import ouroboros.tools.review as review

    monkeypatch.setattr(review, "reviewer_context_window", lambda model, **binding: SizedWindow(
        1_000_000, density_scope=local_scope if binding.get("use_local") else _scope(model), use_local=binding.get("use_local")))
    monkeypatch.setattr(review, "run_cmd", lambda *a, **kw: "")
    monkeypatch.setattr(review, "_REVIEW_PROMPT_TEMPLATE_STABLE", "{preamble}")
    monkeypatch.setattr(review, "_REVIEW_PROMPT_TEMPLATE_DYNAMIC",
                        "{current_files_section}\n{diff_text}\n{changed_files}")

    def assemble(files_section, staged_diff):
        stable = review._REVIEW_PROMPT_TEMPLATE_STABLE.format(preamble="g" * (prefix_tokens * 4))
        dynamic = review._REVIEW_PROMPT_TEMPLATE_DYNAMIC.format(
            current_files_section=files_section, diff_text=staged_diff, changed_files="a.py")
        return stable + "\n" + dynamic, len(stable) + 1

    return assemble


def test_triad_cold_store_probes_the_overflowed_slot_once_and_fits(tmp_path, drive, monkeypatch):
    # 600K estimated tokens of irreducible prefix: above the cold cap of a 1M
    # slot (900,000 / 1.65 = 545,454), below its measured cap (745,000).
    assemble = _triad_env(monkeypatch, 600_000)
    model = "openai/gpt-5.6-terra"
    progress: list = []
    ctx = SimpleNamespace(drive_root=drive, task_id="triad-test", emit_progress_fn=progress.append,
                          pending_events=[])
    calls: list = []
    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=_probe_chat(calls)):
        prompt, _stable, overflow = admission.fit_triad_prompt(
            [model], assemble, "full snapshot of a.py", "+x", "a.py", tmp_path, ctx=ctx)

    assert overflow == "", overflow
    assert "full snapshot of a.py" in prompt, "no degradation rung was needed after the witness"
    assert [c["call_type"] for c in calls] == [admission.DENSITY_PROBE_CALL_TYPE]
    assert calls[0]["model"] == model and calls[0]["max_tokens"] == DENSITY_PROBE_MAX_TOKENS
    assert len(calls[0]["messages"][1]["content"]) == DENSITY_PROBE_SAMPLE_CHARS
    assert ce.resolve_review_token_density(drive, model, tokenizer=_scope(model))[1] == "measured"
    events = [e for e in ctx.pending_events if e.get("type") == admission.DENSITY_PROBE_EVENT]
    assert len(events) == 1 and events[0]["surface"] == "triad_review"


@pytest.mark.parametrize("tier", ["standard", "fast"])
def test_cold_packet_probe_sends_the_frozen_seats_tier_and_payer(tmp_path, drive, monkeypatch, tier):
    from ouroboros.review_records import ReviewSlot, ReviewTier

    assemble = _triad_env(monkeypatch, 600_000)
    model = "openai/gpt-5.6-terra"
    witness = "api:openrouter@research#" + "a" * 32 if tier == "fast" else ""
    slot = ReviewSlot("test-seat", model, session_profile="", processing_preference=tier,
                      held_processing=ReviewTier(tier, (model, False), witness) if witness else None)
    ctx = SimpleNamespace(drive_root=drive, task_id="tier-probe", emit_progress_fn=lambda _: None, pending_events=[])
    calls: list = []
    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=_probe_chat(calls)):
        _, _, overflow = admission.fit_triad_prompt(
            [model], assemble, "full snapshot of a.py", "+x", "a.py", tmp_path, ctx=ctx, slots=[slot])

    assert overflow == ""
    [probe] = calls
    assert probe["call_type"] == admission.DENSITY_PROBE_CALL_TYPE
    assert probe["processing_preference"] == tier
    assert probe["processing_connection"] == ((witness, "") if witness else None)
    assert probe["model_account_override"] == ""


def test_oversized_local_packet_probes_locally_beside_a_cloud_native_seat(tmp_path, drive, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import resolve_target
    from ouroboros.remote_recipients import seated_review
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_records import ReviewRequest, ReviewSlot
    from ouroboros.reviewer_slot_config import row_plan_retrieves

    local = "owner-local (local)"
    cloud = ReviewSlot("cloud", "openrouter::openai/fixture-reviewer", native_retrieval_override=True)
    # The frozen CLI panel: the wave has a synthetic fallback key, while only
    # the declared cloud seat is entitled to use the network lane.
    plan = {"slot_ids": ["packet", cloud.slot_id], "models": [local, cloud.model],
            "session_profiles": ["", ""], "use_local": [True, cloud.use_local], "retrieves": [False, cloud.retrieves]}
    indices = [i for i in range(len(plan["models"])) if not row_plan_retrieves(plan, i)]
    slots, votes = admission.packet_seats(plan, indices)
    calls = []

    def transport_local(_client, messages, *_args, model_role, **_kwargs):
        calls.append(("local", model_role, len(messages[-1]["content"])))
        return {"role": "assistant", "content": "OK"}, {"prompt_tokens": 18_000, "resolved_model": "local-model"}

    def transport_remote(_client, target, messages, *_args, model_role, **_kwargs):
        calls.append((target["provider"], model_role, len(messages[-1]["content"])))
        return {"role": "assistant", "content": "OK"}, {"prompt_tokens": 18_000, "resolved_model": target["resolved_model"]}

    monkeypatch.setattr(LLMClient, "_chat_local", transport_local)
    monkeypatch.setattr(LLMClient, "_chat_remote", transport_remote)
    monkeypatch.setattr(LLMClient, "_resolve_remote_target",
                        lambda _client, model: resolve_target(model, {"OPENROUTER_API_KEY": "fixture-key"}))
    local_scope = "tokenizer-v1:owned:fixture"
    assemble = _triad_env(monkeypatch, 620_000, local_scope=local_scope)
    ctx = SimpleNamespace(drive_root=drive, task_id="mixed-panel", emit_progress_fn=lambda _t: None, pending_events=[])
    _prompt, _stable, overflow = admission.fit_triad_prompt(
        [slot.model for slot in slots], assemble, "files", "+x", "a.py", tmp_path, ctx=ctx,
        slots=slots, votes=votes, compact_diff=lambda: "")

    # The native seat goes through its own transport and carries its own brief.
    client = LLMClient()
    executor = NativeToolRoundReviewExecutor(ReviewAssignment(ReviewRequest(surface="own_body", goal="fixture"), cloud))
    brief = "Synthetic native brief"
    with seated_review(cloud):
        reply, _usage = client.chat(**executor._chat_kwargs([{"role": "user", "content": brief}], [], 8))

    assert reply["content"] == "OK"
    assert calls == [("local", "reviewer:packet", DENSITY_PROBE_SAMPLE_CHARS),
                     ("openrouter", cloud.model_role, len(brief))]
    # The transport double returned usage but no physical witness for this packet.
    assert "REVIEW_BLOCKED" in overflow
    assert ce.resolve_review_token_density(drive, local, tokenizer=local_scope)[1] == "cold_conservative"


def test_triad_warm_store_never_probes(tmp_path, drive, monkeypatch):
    assemble = _triad_env(monkeypatch, 600_000)
    model = "openai/gpt-5.6-terra"
    ce.record_token_density(drive, model, prompt_chars=400_000, prompt_tokens=90_000, tokenizer=_scope(model))
    calls: list = []
    ctx = SimpleNamespace(drive_root=drive, task_id="t", emit_progress_fn=lambda _t: None, pending_events=[])
    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=_probe_chat(calls)):
        _prompt, _stable, overflow = admission.fit_triad_prompt(
            [model], assemble, "full snapshot of a.py", "+x", "a.py", tmp_path, ctx=ctx)
    assert overflow == "" and calls == []


def test_triad_budget_refused_probe_keeps_the_typed_fit_terminal(tmp_path, drive, monkeypatch):
    assemble = _triad_env(monkeypatch, 800_000)  # above even the measured cap
    model = "openai/gpt-5.6-terra"
    ctx = SimpleNamespace(drive_root=drive, task_id="t", emit_progress_fn=lambda _t: None, pending_events=[])

    def refused(llm, **kwargs):
        raise BudgetExceeded("global budget exhausted")

    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=refused):
        _prompt, _stable, overflow = admission.fit_triad_prompt(
            [model], assemble, "full snapshot of a.py", "+x", "a.py", tmp_path, ctx=ctx)
    assert "REVIEW_BLOCKED" in overflow
    events = [e for e in ctx.pending_events if e.get("type") == admission.DENSITY_PROBE_EVENT]
    assert len(events) == 1 and events[0]["outcome"] == "budget_refused"


def test_triad_without_a_ctx_never_sends(tmp_path, drive, monkeypatch):
    """A bare fit-check (no ctx, no drive root to record a witness on) is the
    pre-rung behaviour byte for byte: no send, the cold cap, the typed block."""
    assemble = _triad_env(monkeypatch, 600_000)
    calls: list = []
    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=_probe_chat(calls)):
        _prompt, _stable, overflow = admission.fit_triad_prompt(
            ["openai/gpt-5.6-terra"], assemble, "full snapshot of a.py", "+x", "a.py", tmp_path)
    assert "REVIEW_BLOCKED" in overflow and calls == []


def test_triad_probes_every_overflowing_cold_slot_and_recomputes_the_quorum_cap(tmp_path, drive, monkeypatch):
    """Three DISTINCT cold models (the shipped panel shape): the rung probes
    every overflowing slot — not the first witness only — so the quorum cap
    (the quorum-th largest slot cap) moves and the prompt fits undegraded."""
    import ouroboros.tools.review as review
    from ouroboros.tools.review_synthesis import quorum_input_token_limit

    assemble = _triad_env(monkeypatch, 600_000)
    models = ["openai/gpt-5.6-terra", "anthropic/claude-fable-5.1", "x-ai/grok-4.6"]

    def caps() -> dict:
        return {m: review.calibrated_input_token_limit(
            m, context_window=SizedWindow(1_000_000, density_scope=_scope(m)), output_reserve=50_000, tokenizer_margin=50_000,
            drive_root=drive) for m in models}

    cold_caps = caps()
    assert quorum_input_token_limit(models, cold_caps) < 600_000
    ctx = SimpleNamespace(drive_root=drive, task_id="triad-3", emit_progress_fn=lambda _t: None,
                          pending_events=[])
    calls: list = []
    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=_probe_chat(calls)):
        prompt, _stable, overflow = admission.fit_triad_prompt(
            models, assemble, "full snapshot of a.py", "+x", "a.py", tmp_path, ctx=ctx)

    assert overflow == "", overflow
    assert "full snapshot of a.py" in prompt, "no degradation rung after the witnesses"
    assert [c["model"] for c in calls] == models, "one probe per overflowing cold slot"
    assert all(ce.resolve_review_token_density(drive, m, tokenizer=_scope(m))[1] == "measured" for m in models)
    measured_caps = caps()
    assert all(measured_caps[m] > cold_caps[m] for m in models)
    assert quorum_input_token_limit(models, measured_caps) >= 600_000
    # Why a first-witness short-circuit was wrong: with only the first slot
    # measured the quorum cap is still the cold one and the pack still overflows.
    assert quorum_input_token_limit(models, {**cold_caps, models[0]: measured_caps[models[0]]}) < 600_000
    events = [e for e in ctx.pending_events if e.get("type") == admission.DENSITY_PROBE_EVENT]
    assert sorted(e["model"] for e in events) == sorted(models)


def test_triad_probes_only_the_cold_overflowing_slots(tmp_path, drive, monkeypatch):
    assemble = _triad_env(monkeypatch, 600_000)
    warm, cold_a, cold_b = "openai/gpt-5.6-terra", "anthropic/claude-fable-5.1", "x-ai/grok-4.6"
    ce.record_token_density(drive, warm, prompt_chars=400_000, prompt_tokens=90_000, tokenizer=_scope(warm))
    ctx = SimpleNamespace(drive_root=drive, task_id="t", emit_progress_fn=lambda _t: None, pending_events=[])
    calls: list = []
    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=_probe_chat(calls)):
        _prompt, _stable, overflow = admission.fit_triad_prompt(
            [warm, cold_a, cold_b], assemble, "full snapshot of a.py", "+x", "a.py", tmp_path, ctx=ctx)
    assert overflow == ""
    assert [c["model"] for c in calls] == [cold_a, cold_b], "a warm slot never spends a probe"


# --- one physical attempt --------------------------------------------------------

class _CountingTransport:
    """A fake transport on the REAL physical-attempt rail: ``chat`` dispatches
    through ``execute_physical_attempt`` and redials once on a transient
    failure, exactly like the fallback ladder's body-error reroute."""

    def __init__(self, drive, *, transient_first: bool, density: float = 0.9) -> None:
        self.drive, self.transient_first, self.sends = drive, transient_first, []
        self.density = density

    def chat(self, **kwargs):
        from ouroboros.usage_accounting import AttemptRequest, execute_physical_attempt

        chars = sum(len(m["content"]) for m in kwargs["messages"])
        request = AttemptRequest(model=kwargs["model"], provider="openrouter", reservation_usd=0.0,
                                 drive_root=self.drive, task_id="probe-rail", density_scope=_scope(kwargs["model"]),
                                 prompt_tokens_bounded_estimate=chars // 4)

        def physical():
            self.sends.append(kwargs["model"])
            if self.transient_first and len(self.sends) == 1:
                raise RuntimeError("provider body error 429")
            return {"choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": int(chars / 4 * self.density), "completion_tokens": 1}}

        try:
            response = execute_physical_attempt(request, physical)
        except RuntimeError:
            response = execute_physical_attempt(request, physical)  # the ladder's one redial
        return response["choices"][0]["message"], dict(response["usage"])


def _probe(drive, transport, model="openai/gpt-5.6-terra", progress=None) -> str:
    return ce.cold_start_density_probe(
        drive, transport, (progress if progress is not None else []).append, model, "z" * 80_000,
        task_id="t", call_type=admission.DENSITY_PROBE_CALL_TYPE, tokenizer=_scope(model))


def test_probe_is_exactly_one_physical_attempt_even_when_the_transport_would_redial(drive):
    from ouroboros.usage_accounting import PhysicalAttemptLimitExceeded, _claim_physical_dispatch

    transport = _CountingTransport(drive, transient_first=True)
    progress: list = []
    assert _probe(drive, transport, progress=progress) == "failed"
    assert transport.sends == ["openai/gpt-5.6-terra"], "the redial never reached the provider"
    assert ce.resolve_review_token_density(drive, "openai/gpt-5.6-terra", tokenizer=_scope("openai/gpt-5.6-terra"))[1] == "cold_conservative"
    assert any("Density probe failed (PhysicalAttemptLimitExceeded)" in p for p in progress)
    _claim_physical_dispatch()  # the rail is released with the probe: no limit leaks out
    with pytest.raises(PhysicalAttemptLimitExceeded):
        transport.transient_first = False
        # Outside the probe the same transport redials freely; inside it cannot.
        from ouroboros.usage_accounting import physical_attempt_limit
        with physical_attempt_limit(1):
            _claim_physical_dispatch()
            _claim_physical_dispatch()


def test_probe_one_successful_physical_attempt_records_the_witness(drive):
    transport = _CountingTransport(drive, transient_first=False)
    assert _probe(drive, transport) == "measured"
    assert transport.sends == ["openai/gpt-5.6-terra"]
    assert ce.resolve_review_token_density(drive, "openai/gpt-5.6-terra", tokenizer=_scope("openai/gpt-5.6-terra"))[1] == "measured"


@pytest.mark.parametrize("use_local", [False, True], ids=["remote", "owned-local"])
def test_an_unbound_remote_probe_does_not_send_a_sample(drive, monkeypatch, use_local):
    monkeypatch.setattr("ouroboros.llm_observability.chat_observed", lambda *a, **kw: pytest.fail("unbound send"))
    assert ce.cold_start_density_probe(drive, object(), lambda _text: None, "fixture", "z" * 80_000,
                                      task_id="test", call_type="test", tokenizer="", use_local=use_local) == "unrecorded"


def test_first_send_bound_reads_the_seat_once_and_uses_its_scoped_density(drive, monkeypatch):
    from ouroboros import reviewer_window
    from ouroboros.tools.review_brief_coupling import BriefInputs, first_send_bound

    model, calls = "openai/gpt-5.6-terra", []
    scope = _scope(model)
    brief = BriefInputs(slot_id="frozen", session_profile="account-a", model=model, use_local=False)

    def resolve(name, **binding):
        calls.append((name, binding))
        return reviewer_window.ReviewerWindow(128_000, model=name, density_scope=scope, use_local=False)

    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", resolve)
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **kw: pytest.fail("second route read"))
    cold = first_send_bound(brief)
    ce.record_token_density(drive, model, prompt_chars=400_000, prompt_tokens=250_000, tokenizer="tokenizer-v1:owned:other")
    assert first_send_bound(brief) == cold
    ce.record_token_density(drive, model, prompt_chars=400_000, prompt_tokens=90_000, tokenizer=scope)
    assert first_send_bound(brief) > cold
    assert calls == [(model, {"session": False, "model_role": "reviewer:frozen",
                               "credential_profile_id": "account-a", "use_local": False, "model_route": None})] * 3


# --- the gate's client seam and the shared rung -----------------------------------

def test_gate_uses_the_review_surface_client_seam_and_types_a_constructor_failure(tmp_path, drive, monkeypatch):
    import ouroboros.tools.review as review

    seam = object()
    monkeypatch.setattr(review, "LLMClient", lambda: seam)
    ctx = SimpleNamespace(drive_root=drive, task_id="t", emit_progress_fn=lambda _t: None, pending_events=[])
    seen: list = []

    def chat(llm, **kwargs):
        seen.append(llm)
        return _CountingTransport(drive, transient_first=False).chat(**kwargs)

    with mock.patch("ouroboros.llm_observability.chat_observed", side_effect=chat):
        sized = SizedWindow(1_000_000, density_scope=_scope("m/one"))
        assert admission.density_probe_before_size_refusal(ctx, "m/one", "z" * 80_000, surface="triad_review", window=sized) == "measured"
    assert seen == [seam], "the probe's client comes from review.LLMClient"

    def broken():
        raise RuntimeError("no provider credentials")

    monkeypatch.setattr(review, "LLMClient", broken)
    ctx = SimpleNamespace(drive_root=drive, task_id="t", emit_progress_fn=lambda _t: None, pending_events=[])
    assert admission.density_probe_before_size_refusal(ctx, "m/two", "z" * 80_000, surface="scope_review") == "failed"
    events = [e for e in ctx.pending_events if e.get("type") == admission.DENSITY_PROBE_EVENT]
    assert len(events) == 1 and events[0]["outcome"] == "failed"
    assert "RuntimeError: no provider credentials" in events[0]["reason"]
