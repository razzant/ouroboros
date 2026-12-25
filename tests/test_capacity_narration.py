"""A full local concurrency limit is narrated as local capacity, never as a provider outage.

The real limiter's refusal (its one slot held by a live holder, the caller's deadline spent)
is classified ``transport_unavailable`` with the typed ``model_capacity_unavailable`` code,
and no request is sent. The transport episode keeps its own wait, pacing and retries; only
its words follow that code, per attempt: a later attempt that fails another way, or an
earlier one whose outcome is unknown, keeps the wording it had.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ouroboros.loop_transport as loop_transport
from ouroboros import model_concurrency as mc
from tests.test_loop_transport_wait import _FakeClock
from tests.test_transport_wait_origin import _ctx, _enter, _NoteRecorder, _step

# Real file locks, as in test_model_concurrency.

ROUTE = {"provider": "openrouter", "base_url": "https://provider.invalid/v1", "api_key": "fake-secret"}
TERMINAL = dict(is_context_overflow=False, is_transport_wait=True, is_deadline_exhausted=False,
                wait_cause="transport_unavailable")


@pytest.fixture
def refused_usage(monkeypatch, tmp_path):
    """The usage facts ``loop_llm_call`` stamps from a real slot refusal and the real classifier.

    The refusal goes through the real physical-attempt accounting, whose released capture is
    what makes it a never-sent ``transport_unavailable``; the bare limiter exception alone
    classifies as a transient provider failure."""
    from ouroboros import config
    from ouroboros import usage_accounting as ua
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    mc.reset_for_tests()
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    scope = ua.UsageScope(drive_root=tmp_path, task_id="root", root_task_id="root")
    sends = []
    wrapped = mc.limit_physical_send(ROUTE, lambda: sends.append(True) or {"answer": "ok"})
    try:
        with ua.usage_scope(scope), mc.model_call_slot("", route=ROUTE):  # another live holder fills the one slot
            with mc.model_call_scope("waiting", deadline_ts=0):
                with pytest.raises(mc.ModelSlotTimeout) as refused:
                    ua.execute_physical_attempt(
                        ua.AttemptRequest(model="m", provider="openrouter", reservation_usd=.2), wrapped,
                        extractor=lambda _r: ({"prompt_tokens": 3, "completion_tokens": 2}, .1, True))
    finally:
        mc.reset_for_tests()
    assert sends == [] and getattr(refused.value.physical_attempt_capture, "state", None) == "released"
    classification = classify_llm_exception(refused.value)
    assert (classification.kind, classification.provider_code) == ("transport_unavailable", mc.ModelSlotUnavailable.code)
    return {"_last_llm_error_kind": classification.kind, "_last_llm_provider_code": classification.provider_code,
            "_last_llm_attempt_custody": "released"}


@pytest.mark.parametrize("waited", [180.0, 0.0])
def test_the_terminal_names_local_capacity_and_the_unsent_last_request(refused_usage, waited):
    text = loop_transport.provider_terminal_fallback_text(refused_usage, waited_sec=waited, **TERMINAL)

    assert text.startswith("⚠️ The queue under Requests at once per model could not start ")
    assert "Requests at once per model" in text and "so it was not sent" in text
    assert "outage" not in text and "did not reach the provider" not in text
    assert text.endswith("Last reported code: model_capacity_unavailable.")
    assert "the work ended" in text and ("3.0 min" in text) == bool(waited)


def test_a_full_own_queue_never_opens_the_fallback_list(refused_usage):
    """Owner, 13 Nov 2026: a work whose send found no slot in the install's own queue waits and keeps its model; the
    fallback list is for a model that failed. On the real limiter's and classifier's facts: that refusal closes the
    walk, while the same never-sent attempt with a cause outside the install (a broken connect) keeps it open."""
    ctx = _ctx(is_direct_chat=False, _accumulated_usage=dict(refused_usage))
    kind = refused_usage["_last_llm_error_kind"]
    assert kind == "transport_unavailable" and mc.capacity_refusal(refused_usage)
    assert loop_transport.fallback_chain_allowed(ctx, kind, None, refused_usage) is False
    connect = {**refused_usage, "_last_llm_provider_code": "connect_error"}
    assert loop_transport.fallback_chain_allowed(ctx, kind, None, connect) is True


def test_a_queued_send_tells_its_work_that_it_waits_and_keeps_its_model():
    """The feed reads the wait while it lasts; the work's own count takes the seconds of each send that got its slot,
    and nothing else moves it (the mind reads that count on its facts line)."""
    said, usage = [], {}
    note = loop_transport.slot_wait_note(said.append, usage)
    note(0.0)
    note(600.0)
    assert said[0] == ("🌐 This request is waiting in the model queue under Requests at once per model "
                       "(nothing sent, $0) and keeps its model.")
    assert "(10 min so far; nothing sent, $0)" in said[1] and usage == {}
    note(630.0, True)
    note(120.0, True)
    assert usage == {loop_transport.SLOT_WAITED_KEY: 750.0} and len(said) == 2
    loop_transport.slot_wait_note(None, usage)(5.0)  # a work with no feed still counts, and says nothing
    loop_transport.slot_wait_note(None, usage)(30.0, True)
    assert usage == {loop_transport.SLOT_WAITED_KEY: 780.0}


def test_a_call_for_its_engine_tells_of_a_start_and_of_a_silence_after_an_interval_until_a_pause(monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.llm_attempt import _PhysicalSendNotStarted

    clock, said = SimpleNamespace(now=1.0), []
    monkeypatch.setattr(mc, "time", SimpleNamespace(monotonic=lambda: clock.now))
    with mc.slot_wait_notes(loop_transport.slot_wait_note(said.append)):
        noted = mc.engine_wait_turn(0.0, None, "daemon_unreachable")
        assert noted is None and not said  # a moment's silence is not worth a line
        noted = mc.engine_wait_turn(0.0, noted, "daemon_starting")
        assert mc.engine_wait_turn(0.0, noted, "daemon_starting") == noted == 1.0
        clock.now = 420.0
        mc.engine_wait_turn(0.0, noted, "daemon_not_answering")
        mc.engine_wait_turn(0.0, None, "daemon_recovery_only", "atlas")
        for fence, reason in (({"state": "closed"}, "owner_pause"), ({"state": "unknown", "reason": "gap"}, "gap")):
            monkeypatch.setattr(owner_pause, "scope_fence", lambda fence=fence: fence)
            with pytest.raises(_PhysicalSendNotStarted) as ended:
                mc.engine_wait_turn(0.0, None, "daemon_starting")
            assert ended.value.control_reason == reason
    assert said == [
        "🌐 The local Claudexor engine is still starting; this request waits for it (nothing sent, $0) and keeps its model.",
        "🌐 The local Claudexor engine is not answering; this request waits for it (7 min so far; nothing sent, $0) and "
        "keeps its model.",
        "🌐 The Claudexor engine on atlas is still starting; this request waits for it (7 min so far; nothing sent, $0) and "
        "keeps its model."]


def test_another_released_failure_and_an_unknown_outcome_keep_their_own_words(refused_usage):
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY

    connect = {**refused_usage, "_last_llm_provider_code": "connect_error"}
    assert "ended as an outage" in loop_transport.provider_terminal_fallback_text(
        connect, waited_sec=60.0, **TERMINAL)
    # An earlier attempt with no known outcome: nothing claims that no request was sent.
    unknown = {**refused_usage, RESTORED_UNKNOWN_ROUND_KEY: {"attempt-1": {}}}
    text = loop_transport.provider_terminal_fallback_text(unknown, waited_sec=60.0, **TERMINAL)
    assert text.startswith("⚠️ The saved round has no confirmed provider outcome.")
    assert "not sent" not in text and "The queue under" not in text
    assert "No further retry or paid fallback was sent" in text
    pending = {**refused_usage, "_pending_transport_outcome": {"physical_attempt_id": "pa-dispatched"}}
    assert loop_transport.provider_terminal_fallback_text(pending, waited_sec=60.0, **TERMINAL).startswith(
        "⚠️ The dispatched attempt has no confirmed provider outcome.")


def test_the_wait_notes_follow_the_latest_attempt(refused_usage, tmp_path, monkeypatch):
    _FakeClock(monkeypatch)
    usage = dict(refused_usage)
    ctx = _ctx(is_direct_chat=True, _accumulated_usage=usage)
    notes = _NoteRecorder()

    episode = _enter(tmp_path, ctx, notes)
    episode.note_due = True
    assert _step(episode, tmp_path, SimpleNamespace(_ctx=ctx), notes)

    entry, still = notes.texts
    assert entry.startswith("🌐 The model queue could not start this request. It was not sent.")
    assert still.startswith("🌐 Still waiting for the model queue") and "latest request was not sent" in still
    assert not any("outage" in text or "provider connection" in text for text in notes.texts)

    # A later attempt that got a slot and then could not connect is a connection wait again.
    usage["_last_llm_provider_code"] = "connect_error"
    again = _NoteRecorder()
    episode = _enter(tmp_path, ctx, again, task_id="t-connect")
    episode.note_due = True
    assert _step(episode, tmp_path, SimpleNamespace(_ctx=ctx), again, task_id="t-connect")
    assert "waiting and redialing automatically" in again.texts[0]
    assert again.texts[-1].startswith("🌐 Still waiting for a provider connection")
