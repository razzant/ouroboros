"""Prompt rendering and the single review execution seam.

Split by theme out of ``tests/test_review_substrate_v2.py``. This module owns
the rendered prompt: a prepared packet sent as it is, one render per slot, the
typed undeliverable-route refusal and the absolute default drive root.
"""

import json

from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

from tests._review_substrate_shared import FakeLLM

# --- v6.87.11: the single review execution seam (Phase 5.1 / 5.2) -------------


def test_a_packet_seat_is_sent_its_prepared_messages_as_they_are():
    """The host adds nothing to a prepared packet: a slot's own messages come before the wave's, cache marks included."""
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment

    wave = [{"role": "system", "content": [{"type": "text", "text": "STABLE",
                                            "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                                           {"type": "text", "text": "DYNAMIC"}]},
            {"role": "user", "content": "Review the staged change and context above."}]
    own = [{"role": "user", "content": "this seat's own packet"}]
    request = ReviewRequest(surface="multi_model_review", goal="g", messages=wave, slot_messages={"s2": own})
    sent = {slot: ApiChatReviewExecutor(ReviewAssignment(request=request, slot=ReviewSlot(slot_id=slot, model="m"))).messages
            for slot in ("s1", "s2")}
    assert sent == {"s1": wave, "s2": own}


def test_prompt_record_keeps_request_slot_messages_shape(tmp_path):
    """The durable prompt record still carries request/slot/messages, in order,
    with the route's own projection supplying the last key."""
    llm = FakeLLM()
    run_review_request(
        ReviewRequest(surface="scope", goal="g", task_id="prompt-shape"),
        slots=[ReviewSlot(slot_id="s1", model="m")],
        drive_root=tmp_path,
        llm=llm,
    )
    from ouroboros.observability import read_blob_ref

    manifests = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted((tmp_path / "observability" / "calls").glob("*/*.json"))]
    payloads = [read_blob_ref(tmp_path, manifest["full_payload_ref"]) for manifest in manifests
                if isinstance(manifest, dict) and isinstance(manifest.get("full_payload_ref"), dict)]
    prompt_payloads = [p for p in payloads if isinstance(p, dict) and "messages" in p]
    assert prompt_payloads
    assert list(prompt_payloads[0]) == ["messages", "request", "slot"]  # sorted on disk
    assert prompt_payloads[0]["slot"]["route"] == "api_chat"


def test_slot_prompt_is_rendered_once_per_slot(tmp_path, monkeypatch):
    """5.2: the prompt record and both permitted physical sends share ONE lazy
    rendering — the substrate never re-assembles the pack per attempt. The second
    send is the P3 rail's one same-slot retry of a transport failure (the acceptance
    format-repair resend that once supplied it left with task acceptance)."""
    import ouroboros.review_execution as rx

    calls = {"n": 0}
    real = rx._request_messages

    def _counted(request, slot):
        calls["n"] += 1
        return real(request, slot)

    # Patch the OWNER module: the api_chat executor renders through it.
    monkeypatch.setattr(rx, "_request_messages", _counted)

    class RetryLLM:
        def __init__(self):
            self.sends = 0

        def chat(self, **kwargs):
            self.sends += 1
            if self.sends == 1:
                raise TimeoutError("transient timeout")
            return {"content": json.dumps({"verdict": "PASS", "findings": [], "summary": "ok"})}, {}

    llm = RetryLLM()
    result = run_review_request(
        ReviewRequest(
            surface="multi_model_review", goal="g", subject="diff",
            policy={"min_successful_slots": 1}, task_id="lazy-render",
            call_type="multi_model_review",
        ),
        slots=[ReviewSlot(slot_id="s1", model="m")],
        drive_root=tmp_path,
        llm=llm,
    )
    assert llm.sends == 2        # the P3 retry resends once on the same slot
    assert result.actors[0]["status"] == "ok"
    assert calls["n"] == 1       # rendered once for the record AND both sends


def test_undeliverable_route_is_a_typed_refusal_not_a_fallback(tmp_path):
    """5.1: a route that cannot deliver THIS slot (here: an agent_session slot
    whose surface supplied no session root/task) refuses on its own slot. It
    never silently falls back to another transport, and it never reaches a
    chat client."""
    from ouroboros.review_execution import (
        ReviewAssignment,
        ReviewRouteKind,
        ReviewRouteUnavailable,
        _execute_slot_attempt,
    )

    request = ReviewRequest(surface="scope", goal="g", task_id="route")
    slot = ReviewSlot(slot_id="s1", model="m", timeout_sec=5, route=ReviewRouteKind.AGENT_SESSION)
    assignment = ReviewAssignment(request=request, slot=slot)
    llm = FakeLLM()
    try:
        _execute_slot_attempt(assignment, llm=llm)
    except ReviewRouteUnavailable as exc:
        assert "agent_session" in str(exc)
    else:  # pragma: no cover - the seam must refuse
        raise AssertionError("unimplemented route must raise ReviewRouteUnavailable")
    assert llm.calls == []

    # The refusal is contained before dispatch: the panel stays honest and free.
    result = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=llm)
    assert result.aggregate_signal == "DEGRADED"
    assert result.actors[0]["status"] == "not_dispatched"
    assert llm.calls == []


def test_route_kinds_carry_no_harness_names():
    """Part IV: only api_chat and agent_session ever exist in the core."""
    from ouroboros.review_execution import ReviewRouteKind

    assert {kind.value for kind in ReviewRouteKind} == {"api_chat", "agent_session"}
    assert ReviewSlot(slot_id="s", model="m").route is ReviewRouteKind.API_CHAT


def test_default_drive_root_is_the_absolute_config_root_never_cwd_relative(tmp_path, monkeypatch):
    """ISO-DRIP regression: the coordinator's shipped default was the RELATIVE
    ``../data`` — with any cwd under a repo/ that names the live data root's
    sibling, so default-constructed coordinators dripped synthetic review
    records into live observability (or, on trees with the absolute-root
    guard, silently LOST them into empty refs). The default must resolve to
    the absolute config SSOT: records really land there, and nothing is ever
    created relative to the cwd."""
    import ouroboros.config as config

    apphome = tmp_path / "apphome"
    repo = apphome / "repo"
    repo.mkdir(parents=True)
    configured = tmp_path / "configured_data"
    monkeypatch.setattr(config, "DATA_DIR", configured)
    monkeypatch.chdir(repo)

    class OkLLM:
        def chat(self, **kwargs):
            return {"content": "[]"}, {"prompt_tokens": 2, "completion_tokens": 1}

    result = run_review_request(
        ReviewRequest(surface="multi_model_review", goal="iso-drip probe", task_id="iso-drip"),
        slots=[ReviewSlot(slot_id="slot_1", model="api/m", timeout_sec=10)],
        drive_root=None,  # the shipped default under test
        llm=OkLLM(),
    )
    actor = result.actors[0]
    # The records were REALLY written (not swallowed into empty refs) ...
    assert actor["prompt_ref"].get("manifest_ref", {}).get("path")
    assert actor["response_ref"].get("manifest_ref", {}).get("path")
    # ... into the configured absolute root ...
    assert (configured / "observability").is_dir()
    # ... and never cwd-relative: no ../data sibling, nothing under the cwd.
    assert not (apphome / "data").exists()
    assert list(repo.iterdir()) == []
