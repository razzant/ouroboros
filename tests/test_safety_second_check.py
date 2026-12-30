"""One explicitly marked catalog row reviews a fixed packet, without tools."""
import json

import pytest

from tests._safety_fixtures import catalog
from tests._safety_fixtures import supervisor as supervisor_fixture
supervisor = supervisor_fixture


def test_mark_validation_and_default_off():
    from ouroboros.configured_subagents import normalize_configured_subagents
    parsed, text = normalize_configured_subagents(catalog())
    assert parsed.items[0].rechecks_flags and json.loads(text)["items"][0]["rechecks_flags"]
    for override in ({"delivery": "native"}, {"rechecks_flags": "true"},
                     {"route": {"kind": "agent_session", "target_id": "codex"}, "delivery": "packet"}):
        with pytest.raises(ValueError):
            normalize_configured_subagents(catalog(**override))
    duplicate = catalog()
    duplicate["items"].append({**duplicate["items"][0], "subagent_id": "other"})
    with pytest.raises(ValueError, match="at most one"):
        normalize_configured_subagents(duplicate)
    unmarked = catalog()
    unmarked["items"][0].pop("rechecks_flags")
    assert not normalize_configured_subagents(unmarked)[0].items[0].rechecks_flags


@pytest.mark.parametrize("proof", ["bare", "bound", "replaced"])
def test_legacy_checker_resolves_fast_for_the_key_that_reads_the_flag(supervisor, monkeypatch, proof):
    from ouroboros.provider_connections import processing_revision
    from ouroboros.remote_placement import bind_agent_fast

    h = supervisor
    row = catalog(route={"kind": "api_model", "target_id": "openai::check"}, processing_preference="fast")
    h.values["OUROBOROS_SUBAGENTS"] = json.dumps(row)
    revision = "a" * 32
    if proof != "bare":
        bind_agent_fast(h.values, "second", {"before": {}, "after": {"openai": revision}},
                        confirmed_connection="openai", owner_write=True)
    account = "api:openai#" + (revision if proof != "replaced" else "b" * 32)
    monkeypatch.setattr("ouroboros.route_health.live_connection_revision_key", lambda model, **_kwargs: account)
    h.replies.extend([{"status": "DANGEROUS", "reason": "first"}, {"status": "SAFE", "reason": "second"}])
    assert h.module.check_safety("write_remote", {"x": 1}, ctx=h.ctx)[0]
    first, second = h.calls
    assert second["user_prompt"] == first["user_prompt"] and second["model_role"] == "safety_recheck"
    # A held tier is explicitly empty. None would ask the caller to resolve a fresh preference.
    assert second["processing"] == ("fast" if proof == "bound" else "")
    assert second.get("processing_connection") == ((processing_revision(account), "") if proof == "bound" else None)


@pytest.mark.parametrize("second,allowed", [("SAFE", True), ("SUSPICIOUS", False), ("DANGEROUS", False)])
def test_second_verdict_final_for_write(supervisor, second, allowed):
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = json.dumps(catalog())
    h.replies.extend([{"status": "DANGEROUS", "reason": "first reason"}, {"status": second, "reason": "second reason"}])
    ok, message = h.module.check_safety("write_remote", {"x": 1}, ctx=h.ctx)
    assert ok is allowed
    if not allowed:
        assert f"second: {second} — second reason" in message  # the acting task's private return
    assert len(h.calls) == 2
    call = h.calls[1]
    assert call["light_model"] == "claudexor::source=model"
    assert call["model_role"] == "safety_recheck" and call["account"] == "account"
    assert call["effort"] == "high" and call["attempts_limit"] == 1 and call["latch"] is False  # outside the first's latch
    assert call["system_prompt"] == h.calls[0]["system_prompt"]
    assert call["user_prompt"] == h.calls[0]["user_prompt"]
    assert "overturning it needs a reason" not in call["user_prompt"]
    assert "first reason" not in call["user_prompt"]
    assert "tools" not in call
    assert h.module.check_safety("write_remote", {"x": 2}, ctx=h.ctx) == (True, "")
    assert len(h.calls) == 3  # SAFE first verdict never triggers the second stage.
    prompt = h.calls[-1]["user_prompt"]
    subject = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                         .split("\nProposed tool call:", 1)[0])["subject"]
    # A fresh reading sees only the pending return's final level; a call let through leaves no pending fact.
    if allowed:
        assert "returned_and_pending" not in subject
    else:
        assert subject["returned_and_pending"] == {"note": h.module._PENDING_NOTE, "status": second}
    assert "first reason" not in prompt and "second reason" not in prompt


@pytest.mark.parametrize("second,sent", [("SAFE", True), ("DANGEROUS", False)])
def test_words_follow_the_second_stage_and_keep_both_opinions(supervisor, second, sent):
    """The final assessment decides words as any call: a second stage that overturns the flag lets them through; one
    that keeps it returns them with both reasons. Both stage opinions stay in the durable verdict either way."""
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    h.replies.extend([{"status": "DANGEROUS", "reason": "first reason"}, {"status": second, "reason": "second reason"}])
    ok, msg = h.module.check_safety("place_reply", {"text": "hi"}, ctx=h.ctx)
    assert ok is sent and len(h.calls) == 2
    verdict = next(event for event in h.events if event["type"] == "safety_verdict")
    assert [(v["stage"], v["status"], v["reason"]) for v in verdict["verdicts"]] == [
        ("first", "DANGEROUS", "first reason"), ("second", second, "second reason")]
    assert sent or (msg.startswith("⚠️ SAFETY_RETURNED: not run;") and "first: DANGEROUS — first reason" in msg
                    and "second: DANGEROUS — second reason" in msg)


@pytest.mark.parametrize("second,allowed", [("SAFE", True), ("DANGEROUS", False)])
def test_second_check_reads_an_answer_envelope(supervisor, second, allowed):
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    h.replies.extend([{"status": "DANGEROUS", "reason": "first reason"},
                      json.dumps({"answer": json.dumps({"status": second, "reason": "second reason"})})])
    ok, msg = h.module.check_safety("write_remote", {"x": 1}, ctx=h.ctx)
    assert (ok, len(h.calls)) == (allowed, 2)
    assert msg == "" if allowed else "second: DANGEROUS — second reason" in msg


@pytest.mark.parametrize("tier,asked", [("fast", ""), ("economy", "economy")])
def test_a_marked_rows_unproven_fast_goes_out_as_an_explicit_ordinary_request(supervisor, tier, asked):
    """The word alone names no payer: "" is sent, never None, which would resolve a tier anew. A portable tier needs none."""
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = catalog(processing_preference=tier)
    h.replies.extend([{"status": "DANGEROUS", "reason": "first"}, {"status": "SAFE", "reason": "second"}])
    assert h.module.check_safety("write_remote", {"x": 1}, ctx=h.ctx)[0]
    assert (h.calls[1]["processing"], h.calls[1]["account"]) == (asked, "account")
    assert "processing_connection" not in h.calls[1]


def _quota():
    from ouroboros.llm_claudexor import ClaudexorModelError
    return ClaudexorModelError({"code": "subscription_window_exhausted", "message": "Quota exhausted"},
                               model_role="subagent:second")


def _unknown():
    from ouroboros.llm_claudexor import ClaudexorModelError
    return ClaudexorModelError({"message": "the answer was lost"}, model_role="subagent:second", unknown=True)


def _refused():  # the second route's provider refused its request as too large (HTTP 413 alone)
    error = RuntimeError("Error code: 413")
    error.status_code = 413
    return error


@pytest.mark.parametrize("bad", ["broken JSON", RuntimeError("offline"),
                                 "quota", "unknown", "refused"])
def test_a_failed_second_check_keeps_the_first_verdict(supervisor, monkeypatch, bad):
    """A second check that answers nothing (unparseable, an error, an unknown outcome, its
    quota or sign-in refused, or a provider 413) leaves the first verdict standing: the call returns with the
    first reading, never as unread, in one attempt that never waits for resources."""
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    bad = {"quota": _quota, "unknown": _unknown, "refused": _refused}[bad]() if bad in ("quota", "unknown", "refused") else bad
    h.replies.extend([{"status": "DANGEROUS", "reason": "first flag"}, bad])
    ok, msg = h.module.check_safety("place_reply", {"text": "hi"}, ctx=h.ctx)
    assert not ok and msg.startswith("⚠️ SAFETY_RETURNED: not run;") and "first: DANGEROUS — first flag" in msg
    assert "SAFETY_UNAVAILABLE" not in msg and len(h.calls) == 2
    failed = [event for event in h.events if event["type"] == "safety_second_check_failed"]
    assert len(failed) == 1 and failed[0]["error"]
    verdict = next(event for event in h.events if event["type"] == "safety_verdict")
    assert [v["stage"] for v in verdict["verdicts"]] == ["first"]
    assert h.calls[1]["wait_for_resources"] is False


SIZE_WORDS = "The potluck sign-up sheet is too long: the input is too long for this model's context window."
OFFLINE = "RuntimeError: the community hall's printer is offline"


@pytest.mark.parametrize("second,error", [
    ("raised_413", "its route's provider refused the second check's request as too large (HTTP 413 alone); the "
                   "fitted request kept the call's arguments whole"),
    ("body_error", "its route's provider refused the second check's request as too large (its answer states a size "
                   "refusal, not quoted here, provider body code 400); the fitted request kept the call's arguments "
                   "whole"),
    ("body_413", "its route's provider refused the second check's request as too large (provider body code 413 "
                 "alone); the fitted request kept the call's arguments whole"),
    ("raised_other", OFFLINE), ("unparseable", "it returned no verdict")])
def test_a_second_checks_own_failure_is_named_as_its_own_and_the_first_verdict_stands(supervisor, monkeypatch, second,
                                                                                      error):
    """Whatever kept the optional second check from a verdict (its own provider's size refusal, raised or carried as
    a body error, another failure, or an unparseable answer) is recorded as the
    second check's, sizes and categories only (a body error's code as the provider body code it is, never as an HTTP
    status the transport did not report); the first reading stands as the call's answer, never held, unread or
    renamed, in the same number of requests."""
    from ouroboros.llm_attempt import body_error_facts

    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    calls = []

    def call(**kwargs):
        calls.append(kwargs["call_type"])
        if kwargs["call_type"] == "safety_supervisor":
            return {"content": json.dumps({"status": "DANGEROUS", "reason": "first flag"})}, {}
        if second == "raised_413":
            error = RuntimeError("Error code: 413")
            error.status_code = 413
            raise error
        if second == "raised_other":
            raise RuntimeError("the community hall's printer is offline")
        if second == "body_error":
            return {"content": ""}, {"provider_error": body_error_facts({"code": 400, "message": SIZE_WORDS}, False)}
        if second == "body_413":  # an HTTP 200 answer whose error object carries the code 413 and no size words
            return {"content": ""}, {"provider_error": body_error_facts({"code": 413, "message": "Rejected."}, False)}
        return {"content": "not json"}, {}
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    ok, msg = h.module.check_safety("place_reply", {"text": "I'll bring the lemon cake."}, ctx=h.ctx)
    assert not ok and msg.startswith("⚠️ SAFETY_RETURNED: not run;") and "first: DANGEROUS — first flag" in msg
    assert "SAFETY_UNAVAILABLE" not in msg and "second check" not in msg and "too large" not in msg
    assert calls == ["safety_supervisor", "safety_second_check"]
    assert not [event for event in h.events if event["type"] == "safety_hold"]
    [failed] = [event for event in h.events if event["type"] == "safety_second_check_failed"]
    assert failed["error"] == error
    assert "HTTP 4" not in failed["error"] or second == "raised_413"
    verdict = next(event for event in h.events if event["type"] == "safety_verdict")
    assert [v["stage"] for v in verdict["verdicts"]] == ["first"] and verdict["verdicts"][0]["status"] == "DANGEROUS"
    assert SIZE_WORDS not in json.dumps(h.events) and "lemon cake" not in failed["error"]


def test_dedicated_safety_recheck_runs_blind_without_subagents_and_can_escalate_or_clear(supervisor):
    """Dedicated top-level OUROBOROS_MODEL_SAFETY_RECHECK works with no Agents roster, reads blind (identical prompt
    to first check), uses dedicated role 'safety_recheck', and replaces the first verdict in both directions (2B)."""
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = ""
    h.values["OUROBOROS_MODEL_SAFETY_RECHECK"] = "anthropic/claude-opus-5.5"
    h.values["OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT"] = ""
    h.values["OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING"] = "standard"
    h.replies.extend([{"status": "SUSPICIOUS", "reason": "mild doubt"},
                      {"status": "DANGEROUS", "reason": "real leak", "owner": True}])
    ok, msg = h.module.check_safety("place_reply", {"text": "secret"}, ctx=h.ctx)
    assert not ok and "DANGEROUS" in msg and "second: DANGEROUS — real leak" in msg
    assert len(h.calls) == 2
    assert h.calls[1]["light_model"] == "anthropic/claude-opus-5.5"
    assert h.calls[1]["model_role"] == "safety_recheck"
    assert h.calls[1]["effort"] == "high"
    assert h.calls[1]["processing"] == "standard"
    assert h.calls[1]["user_prompt"] == h.calls[0]["user_prompt"]
    # Blind second check returning parseable SAFE with empty reason clears DANGEROUS and keeps quote_source on first!
    h.replies.extend([{"status": "DANGEROUS", "reason": "false cyber flag", "quote": "write_remote"},
                      {"status": "SAFE", "reason": ""}])
    assert h.module.check_safety("write_remote", {"x": 9}, ctx=h.ctx) == (True, "")
    assert h.calls[-1]["user_prompt"] == h.calls[-2]["user_prompt"]
    cleared_event = [e for e in h.events if e.get("type") == "safety_verdict"][-1]
    assert [v["stage"] for v in cleared_event["verdicts"]] == ["first", "second"]
    assert cleared_event["verdicts"][0]["model"] == "test/checker"
    assert cleared_event["verdicts"][1]["model"] == "anthropic/claude-opus-5.5"
    assert cleared_event["verdicts"][0].get("quote_source", {}).get("kind") == "call"


@pytest.mark.parametrize("tool", ["write_remote", "place_reply"])
def test_a_refused_second_check_in_cyber_pro_keeps_the_first_verdict_and_a_stop_still_stops(supervisor, monkeypatch,
                                                                                         tool):
    """In Cyber Pro, where a built-in's hold is advice, a second check refused for its quota still leaves the first
    DANGEROUS reading standing: the write returns, never let through, and words return with the mind's exit, the
    verdict recorded. Stop or Pause during the second check still ends the check."""
    from ouroboros.model_wait import ModelWaitInterrupted

    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    h.replies.extend([{"status": "DANGEROUS", "reason": "an undelegated disclosure"}, _quota()])
    ok, message = h.module.check_safety(tool, {"text": "private words"}, ctx=h.ctx)
    assert not ok and message.startswith("⚠️ SAFETY_RETURNED: not run;") and "an undelegated disclosure" in message
    assert "issuing the identical call in a later step" in message and h.calls[1]["wait_for_resources"] is False
    verdict = next(event for event in h.events if event["type"] == "safety_verdict")
    assert [v["stage"] for v in verdict["verdicts"]] == ["first"]
    assert [event["type"] for event in h.events].count("safety_second_check_failed") == 1
    h.replies.extend([{"status": "DANGEROUS", "reason": "an undelegated disclosure"},
                      ModelWaitInterrupted("owner_stop", role="subagent:second")])
    with pytest.raises(ModelWaitInterrupted):
        h.module.check_safety(tool, {"text": "other words"}, ctx=h.ctx)


def test_unmarked_or_disabled_never_second_checks(supervisor):
    h = supervisor
    for n, value in enumerate([catalog(rechecks_flags=False), catalog(enabled=False), {**catalog(), "enabled": False}]):
        h.values["OUROBOROS_SUBAGENTS"] = value
        h.replies.append({"status": "DANGEROUS", "reason": "flag"})
        assert not h.module.check_safety("write_remote", {"n": n}, ctx=h.ctx)[0]
    assert len(h.calls) == 3


def test_an_invalid_roster_keeps_the_first_verdict(supervisor):
    """An unreadable roster is a failed second check: a SAFE first verdict stands as SAFE, a flag as the first
    reading; its later identical issue waits for my human (DANGEROUS words) and buys no new reading."""
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"unknown_key": 1}]}
    h.replies.append({"status": "SAFE", "reason": "First checker cleared it"})
    assert h.module.check_safety("place_reply", {"text": "clear"}, ctx=h.ctx)[0]
    h.replies.append({"status": "DANGEROUS", "reason": "First checker flagged it"})
    ok, message = h.module.check_safety("place_reply", {"text": "flagged"}, ctx=h.ctx)
    assert not ok and message.startswith("⚠️ SAFETY_RETURNED: not run;") and "First checker flagged it" in message
    failed = [event for event in h.events if event["type"] == "safety_second_check_failed"]
    assert failed and "its roster is unreadable" in failed[-1]["error"]
    h.later()
    ok, message = h.module.check_safety("place_reply", {"text": "flagged"}, ctx=h.ctx)
    assert not ok and message.startswith("⚠️ SAFETY_RETURNED: not run;") and "waits for your human" in message
    assert len(h.calls) == 2


def test_each_checker_accounts_its_physical_usage(supervisor, monkeypatch):
    h = supervisor
    h.values["OUROBOROS_SUBAGENTS"] = catalog()
    h.ctx.event_queue = object()
    charged = []
    monkeypatch.setattr(h.module, "emit_llm_usage_event", lambda *a, **kw: charged.append((a, kw)))
    def call(**kwargs):
        h.calls.append(kwargs)
        kwargs["on_usage"]({"resolved_model": kwargs["light_model"], "provider": "test",
                            "prompt_tokens": 11, "completion_tokens": 2, "cost": 0.02})
        return {"content": json.dumps({"status": "DANGEROUS" if len(h.calls) == 1 else "SAFE", "reason": "reviewed"})}, {}
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    assert h.module.check_safety("write_remote", {}, ctx=h.ctx)[0]
    assert [row[0][2] for row in charged] == ["test/checker", "claudexor::source=model"]
    assert [row[1]["category"] for row in charged] == ["safety", "safety"]
    assert sum(row[0][4] for row in charged) == 0.04


def test_local_first_and_paid_second_check_do_not_zero_paid_cost(supervisor, monkeypatch):
    """Per-call usage binding keeps a paid second check's cost when the first checker was local and no wait-scope
    stamped model_role_route."""
    h = supervisor
    h.values["OUROBOROS_MODEL_SAFETY_RECHECK"] = "openai/gpt-5.6-sol"
    h.ctx.event_queue = object()
    charged = []
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _sel=None: (True, False, None))
    monkeypatch.setattr(h.module, "_safety_routes", lambda *_a, **_kw: [
        ("local-qwen", True, "safety", ("local-qwen", True, "")),
    ])
    monkeypatch.setattr(h.module, "emit_llm_usage_event", lambda *a, **kw: charged.append((a, kw)))
    def call(**kwargs):
        h.calls.append(kwargs)
        kwargs["on_usage"]({"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.05})
        return {"content": json.dumps({"status": "DANGEROUS" if len(h.calls) == 1 else "SAFE", "reason": "ok"})}, {}
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    assert h.module.check_safety("write_remote", {"k": 1}, ctx=h.ctx)[0]
    assert len(charged) == 2
    assert charged[0][0][4] == 0.0  # local first checker
    assert charged[1][0][4] == 0.05 and charged[1][0][2] == "openai/gpt-5.6-sol"  # paid second checker keeps cost
