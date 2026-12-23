"""Owner-approved managed continuation after upstream recovery, with old custody."""
from datetime import datetime, timedelta, timezone
import itertools
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import loop as loop_mod, loop_transport as transport
from ouroboros.loop import run_llm_loop
from ouroboros.tools.registry import ToolRegistry
from tests.test_loop_transport_wait import _loop_kwargs, _read_network_wait_events


def test_managed_unknown_waits_for_upstream_then_adds_new_input(tmp_path, monkeypatch):
    sends, probes, sleeps, notes = [], [], [], []
    previous = {"physical_attempt_id": "old-paid-attempt", "outcome": "unknown", "model": "test-model"}
    def send(_llm, messages, *args, **kwargs):
        usage = args[8]  # model, tools, effort, retries, logs, task, round, event, usage
        sends.append([dict(row) for row in messages])
        if len(sends) == 1:
            usage.update(_last_llm_error_kind="provider_outcome_unknown", _pending_transport_outcome=dict(previous))
            return None, 0.0
        usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "continued answer"}, 0.0
    def reachable(*args, **kwargs):
        probes.append(kwargs)
        assert len(sends) == 1
        return {"kind": "upstream_http", "status_code": 200} if len(probes) == 3 else {}
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", send)
    monkeypatch.setattr(transport, "upstream_transport_reachable", reachable)
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda seconds, wake: sleeps.append(seconds) or False)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    result, usage, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))
    assert result == "continued answer" and len(sends) == 2 and len(probes) == 3
    assert len(sleeps) == 3  # No cognition or compaction was sent between observations.
    assert sends[0] != sends[1]
    assert any("NEW physical model attempt" in str(row.get("content")) and "old-paid-attempt" in str(row.get("content")) for row in sends[1])
    assert usage["transport_recovery"]["previous_attempt"] == previous
    assert usage["transport_recovery"]["old_outcome"] == "unknown"
    assert any("another charge is possible" in text for text in notes)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    recovered = [row for row in events if row.get("detail") == "new_attempt_after_unknown_outcome"]
    assert recovered[0]["outcome_custody"] == previous


def test_repeated_unknown_does_not_restart_backoff(tmp_path, monkeypatch):
    """Work-order §B9 "repeated unknown creates no burst": a granted continuation
    that dies unknown AGAIN returns to the SAME wait episode — the backoff keeps
    growing, the redial counter keeps counting, and exactly one [SYSTEM NOTICE]
    is appended per real continuation."""
    sends, probes, sleeps, notes = [], [], [], []
    def send(_llm, messages, *args, **kwargs):
        usage = args[8]  # model, tools, effort, retries, logs, task, round, event, usage
        sends.append([dict(row) for row in messages])
        if len(sends) <= 2:  # two unknown outcomes in a row -> two continuations
            usage.update(_last_llm_error_kind="provider_outcome_unknown",
                         _pending_transport_outcome={"physical_attempt_id": f"paid-attempt-{len(sends)}",
                                                     "outcome": "unknown"})
            return None, 0.0
        usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "continued answer"}, 0.0
    def reachable(*args, **kwargs):
        probes.append(kwargs)
        return {"kind": "upstream_http", "status_code": 200}
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", send)
    monkeypatch.setattr(transport, "upstream_transport_reachable", reachable)
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda seconds, wake: sleeps.append(seconds) or False)
    # A wall clock that advances one second per read: the re-arm below must not depend on the
    # platform tick (windows-latest time.time() advances in ~15.6 ms steps under mocked sleeps).
    ticks = itertools.count(time.time() + 1000.0, 1.0)
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=time.monotonic, time=lambda: next(ticks)))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    result, usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert result == "continued answer" and len(sends) == 3 and len(probes) == 2
    # The freshness bound re-arms at the latest unknown outcome: the second probe
    # may not accept evidence that only proves recovery from the first failure.
    assert probes[1]["observed_after"] > probes[0]["observed_after"]
    # The second wait starts where the first left off: no fresh 4s episode.
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]
    notices = [row for row in sends[-1] if "NEW physical model attempt" in str(row.get("content"))]
    assert len(notices) == 2  # one per real continuation — no burst, no extra
    assert usage["transport_recovery"]["previous_attempt"]["physical_attempt_id"] == "paid-attempt-2"
    rows = _read_network_wait_events(tmp_path)
    assert [row["phase"] for row in rows].count("entered") == 1  # one episode for the whole sequence
    repeats = [row for row in rows if row.get("detail") == "continuation_outcome_unknown"]
    assert len(repeats) == 1 and repeats[0]["phase"] == "continued"
    assert repeats[0]["redials"] == 1  # the wait iteration that granted the attempt already counted its redial
    assert repeats[0]["outcome_custody"]["physical_attempt_id"] == "paid-attempt-2"
    waits = [row for row in rows if row["phase"] == "waiting"]
    assert [row["redials"] for row in waits] == [0, 1]  # one redial per wait iteration, never reset
    assert [row["next_sleep_sec"] for row in waits] == [4.0, 8.0] == sleeps


def test_alternating_unknown_and_transport_failures_keep_one_episode(tmp_path, monkeypatch):
    """A granted continuation released before dispatch ($0, ``transport_unavailable``) and a free
    redial that then crosses dispatch and dies unknown both stay in the SAME episode: one ``entered``
    row, a backoff that keeps growing across the flap, one redial per wait iteration, and custody
    that follows the latest unknown attempt."""
    sends, probes, sleeps, notes = [], [], [], []
    kinds = ["provider_outcome_unknown", "transport_unavailable", "provider_outcome_unknown"]
    def send(_llm, messages, *args, **kwargs):
        usage = args[8]  # model, tools, effort, retries, logs, task, round, event, usage
        sends.append([dict(row) for row in messages])
        if len(sends) <= len(kinds):
            kind = usage["_last_llm_error_kind"] = kinds[len(sends) - 1]
            if kind == "provider_outcome_unknown":
                usage["_pending_transport_outcome"] = {"physical_attempt_id": f"paid-attempt-{len(sends)}", "outcome": "unknown"}
            return None, 0.0
        usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "continued answer"}, 0.0
    def reachable(*args, **kwargs):
        probes.append(kwargs)
        return {"kind": "upstream_http", "status_code": 200}
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", send)
    monkeypatch.setattr(transport, "upstream_transport_reachable", reachable)
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda seconds, wake: sleeps.append(seconds) or False)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    result, usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert result == "continued answer" and len(sends) == 4 and len(probes) == 2  # no probe for the free redial
    assert sleeps == [4.0, 8.0, 16.0]  # one episode: the backoff never restarts across the flap
    rows = _read_network_wait_events(tmp_path)
    assert [row["phase"] for row in rows].count("entered") == 1 and not [row for row in rows if row["phase"] == "ended"]
    assert [row["detail"] for row in rows if row["phase"] == "continued"] == [
        "continuation_transport_unavailable", "redial_outcome_unknown"]
    assert [row["redials"] for row in rows if row["phase"] == "waiting"] == [0, 1, 2]
    assert rows[-1]["detail"] == "new_attempt_after_unknown_outcome"
    assert rows[-1]["outcome_custody"]["physical_attempt_id"] == "paid-attempt-3"  # custody follows the latest unknown
    assert usage["transport_recovery"]["previous_attempt"]["physical_attempt_id"] == "paid-attempt-3"
    notices = [row for row in sends[-1] if "NEW physical model attempt" in str(row.get("content"))]
    assert len(notices) == 2 and "paid-attempt-3" in str(notices[-1]["content"])
    # The owner is told that money became unknown when the free redial crossed dispatch (the
    # entry note said "$0"), not only at the next grant; and that the granted attempt never
    # reached the provider (the grant note said "continuing").
    assert sum("another charge is possible" in text for text in notes) >= 2
    assert any("could not reach the provider" in text for text in notes)


def test_grant_without_a_new_attempt_is_not_a_phantom_repeat(tmp_path):
    """After a grant, a round that made NO new physical attempt (a failed probe, a call that yielded
    to control) still carries the sticky unknown kind: the episode keeps its grant and its custody
    untouched and writes no row. Only a fresh unknown attempt — new pending custody — repeats."""
    ctx = SimpleNamespace(task_id="t", _accumulated_usage={})
    episode = transport.TransportWaitEpisode(
        wait_cause="provider_outcome_unknown", started_monotonic=0.0, continuation_granted=True,
        outcome_custody={"physical_attempt_id": "paid-attempt-1"}, wait_iterations=1, redials=1)
    kwargs = dict(msg_present=False, error_kind="provider_outcome_unknown", drive_logs=tmp_path, task_id="t",
                  model="m", emit_progress=lambda *a, **kw: None)
    assert transport.reconcile_transport_wait(episode, ctx, **kwargs) is episode
    assert episode.continuation_granted and episode.outcome_custody == {"physical_attempt_id": "paid-attempt-1"}
    assert _read_network_wait_events(tmp_path) == []
    ctx._accumulated_usage["_pending_transport_outcome"] = {"physical_attempt_id": "paid-attempt-2", "outcome": "unknown"}
    assert transport.reconcile_transport_wait(episode, ctx, **kwargs) is episode
    assert not episode.continuation_granted and episode.redials == 1
    assert episode.outcome_custody["physical_attempt_id"] == "paid-attempt-2"
    assert [(row["phase"], row["detail"], row["redials"]) for row in _read_network_wait_events(tmp_path)] == [
        ("continued", "continuation_outcome_unknown", 1)]


def test_a_refused_redial_does_not_lend_its_grant_to_an_unsent_spare(tmp_path):
    loss = {"round_id": "e:round:1", "failure_code": "provider_outcome_unknown", "physical_attempt_id": "lost"}
    refusal = {"round_id": "e:round:1", "model": "m", "failure_code": "bad_request", "attempt_custody_state": "settled"}
    refs = [loss, refusal]
    usage = {"execution_id": "e", "llm_call_refs": refs, "_last_llm_failure": refusal}
    ctx = SimpleNamespace(task_id="t", active_model="m", active_use_local=True, _accumulated_usage=usage)
    episode = transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", continuation_granted=True,
                                             outcome_custody=loss, wait_iterations=1)
    kwargs = dict(msg_present=False, drive_logs=tmp_path, task_id="t", model="m", round_idx=1,
                  emit_progress=lambda *_a, **_kw: None)

    assert transport.reconcile_transport_wait(episode, ctx, error_kind="bad_request", before_walk=True, **kwargs) is None
    assert not episode.continuation_granted and not episode.ended_detail
    refs.append({"round_id": "e:round:1", "model": "spare", "failure_code": "transport_unavailable",
                 "attempt_custody_state": "released"})
    usage["_last_llm_failure"] = refs[-1]
    assert transport.reconcile_transport_wait(episode, ctx, error_kind="transport_unavailable", walk_start=2, **kwargs) is episode
    assert episode.outcome_custody == loss and not episode.ended_detail
    assert not _read_network_wait_events(tmp_path)


def test_long_wait_logs_one_slice_but_shows_the_whole_time_to_retry(tmp_path, monkeypatch):
    from ouroboros.failure_classification import format_wait_duration

    loss = {"round_id": "e:round:1", "failure_code": "provider_outcome_unknown", "physical_attempt_id": "lost"}
    ctx = SimpleNamespace(task_id="t", active_model="m", active_use_local=True, task_metadata={},
                          _accumulated_usage={"execution_id": "e", "llm_call_refs": [loss]})
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=lambda: 1000.0, time=time.time))
    monkeypatch.setattr(transport, "get_task_idle_timeout_sec", lambda: 300)
    monkeypatch.setattr(transport, "NETWORK_WAIT_NOTE_INTERVAL_SEC", 15)
    sleeps, notes = [], []
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda seconds, _wake: sleeps.append(seconds) or True)
    episode = transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", redial_at=1120.0)
    assert transport.transport_wait_step(episode, tools=SimpleNamespace(_ctx=ctx), error_kind="provider_outcome_unknown",
        drive_root=None, drive_logs=tmp_path, task_id="t", model="m", emit_progress=lambda text, **_kw: notes.append(text),
        incoming_messages=None, owner_msg_seen=None, round_idx=1)
    row, = _read_network_wait_events(tmp_path)
    assert row["phase"] == "waiting" and [row["next_sleep_sec"]] == sleeps == [15.0]
    assert f"Next retry in {format_wait_duration(120)}." in notes[0] and episode.redial_at == 1120.0


@pytest.mark.parametrize("mixed", [False, True], ids=["released", "mixed"])
def test_a_wait_note_says_when_the_latest_request_never_left(tmp_path, monkeypatch, mixed):
    """A repeat that never left after a loss stays visible beside the count, without a price. One whose earlier wire
    variant did leave gets no such words."""
    loss = {"round_id": "e:round:1", "failure_code": "provider_outcome_unknown", "physical_attempt_id": "lost"}
    latest = {"round_id": "e:round:1", "failure_code": "transport_unavailable", "attempt_custody_state": "released",
              "recovery_call_has_unreleased_attempt": mixed}
    ctx = SimpleNamespace(task_id="t", active_model="m", active_use_local=True, task_metadata={},
                          _accumulated_usage={"execution_id": "e", "llm_call_refs": [loss, latest]})
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=lambda: 1000.0, time=time.time))
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda _seconds, _wake: True)
    notes = []
    episode = transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", redial_at=1120.0)
    assert transport.transport_wait_step(episode, tools=SimpleNamespace(_ctx=ctx), error_kind="transport_unavailable",
        drive_root=None, drive_logs=tmp_path, task_id="t", model="m", emit_progress=lambda text, **_kw: notes.append(text),
        incoming_messages=None, owner_msg_seen=None, round_idx=1)
    assert notes == ["1 lost answer; unreported cost remains unknown. Next retry in 2.0 min."
                     + ("" if mixed else " The latest request did not reach the provider.")]


@pytest.mark.parametrize("ending", ["current", "stale", "refused-authority"])
def test_an_ending_without_a_pause_names_the_lost_answer_beside_exact_bytes(tmp_path, monkeypatch, ending):
    """Money, or an authority that refuses, ends a round that lost an answer and cannot park. The count and its unknown
    cost join the host notice once; the retained answer and the authority's own record keep their bytes."""
    from ouroboros import usage_accounting as ua
    from ouroboros.tools import services
    from tests.test_delivery_forced_finalization import _forced_test_context

    loss = {"round_id": "e:round:2", "round": 2, "llm_call_id": "one", "failure_code": "provider_outcome_unknown",
            "physical_attempt_id": "lost", "attempt_custody_state": "unresolved"}
    _, registry, limit, trace = _forced_test_context(tmp_path, usage={"execution_id": "e", "llm_call_refs": [loss]})
    leaving = loop_mod._LoopExitContext(tools=registry, drive_root=tmp_path, task_id="parent1", event_queue=None,
                                        drive_logs=tmp_path / "logs", accumulated_usage=limit.accumulated_usage, llm_trace=trace)
    if ending == "refused-authority":
        refusal = ua.BillingAuthorityUnavailable("fixture", kind="refused", cause="root_lineage_missing")
        text, usage, _ = loop_mod._handle_authority_unavailable(refusal, leaving, limit_ctx=limit)
        assert text == usage["host_notice_row"]["record"]
    else:
        loop_mod._replace_delivery_candidate(registry, limit, trace, "Exact retained answer.", control="replace")
        monkeypatch.setattr(ua, "usage_breakdown", lambda *_a, **_kw: {"physical_calls": 1, "integrity_degraded": False})
        if ending == "stale":  # a service this ending stops lost its output after the answer
            monkeypatch.setattr(services, "stop_task_services", lambda _ctx: [{
                "service_id": "preview", "name": "preview", "lifecycle": "stopped", "artifact_output_failed": True,
                "artifact_outputs": "report.html is missing"}])
        text, usage, _ = loop_mod._handle_budget_exceeded(ua.BudgetExceeded("fixture"), leaving, limit_ctx=limit)
        assert text == "Exact retained answer."
    notice = usage["terminal_host_notice"]
    assert notice.count("1 lost answer; unreported cost remains unknown.") == 1 and "lost answer" not in text
    assert ("STALE-EVIDENCE NOTICE" in notice) is (ending == "stale")
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == "lost"


@pytest.mark.parametrize("presence", [{}, {"current_task_type": "presence"},
                                     {"task_metadata": {"presence": {"binding": "b"}}}])
def test_unknown_policy_admits_direct_turns_but_not_a_readable_operation(tmp_path, presence):
    """Direct turns, including Presence, share bounded recovery; accepted operations only rejoin."""
    notes = []
    direct = SimpleNamespace(task_id="t", is_direct_chat=True, _accumulated_usage={}, **presence)
    episode = transport.reconcile_transport_wait(None, direct, msg_present=False,
        error_kind="provider_outcome_unknown", drive_logs=tmp_path, task_id="t", model="m",
        emit_progress=lambda text, **_kw: notes.append(text))
    assert episode is not None and episode.interactive and episode.wait_cause == "provider_outcome_unknown"
    assert episode.wait_bound_sec is not None and notes and "Stop cancels" not in notes[0]
    readable = {"_pending_transport_outcome": {"physical_attempt_id": "a", "same_operation_recoverable": True}}
    direct._accumulated_usage = readable
    assert transport.reconcile_transport_wait(None, direct, msg_present=False,
        error_kind="provider_outcome_unknown", drive_logs=tmp_path, task_id="t", model="m",
        emit_progress=lambda *a, **kw: pytest.fail("unexpected automatic continuation")) is None


def test_deadline_closes_unknown_wait_without_a_probe_or_send(tmp_path, monkeypatch):
    ctx = SimpleNamespace(task_id="t", task_metadata={"deadline_at": (datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()})
    episode = transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown")
    monkeypatch.setattr(transport, "upstream_transport_reachable", lambda *a, **k: pytest.fail("probe after deadline"))
    assert not transport.continue_unknown_transport(episode, llm=None, tools=SimpleNamespace(_ctx=ctx),
        messages=[], accumulated_usage={}, drive_logs=tmp_path, task_id="t", model="m", emit_progress=lambda *a, **k: None)


@pytest.mark.parametrize("status,ready", [(200, True), (401, True), (405, True), (503, False)])
def test_upstream_probe_is_non_generating_and_uses_resolved_route(tmp_path, monkeypatch, status, ready):
    from ouroboros.llm import LLMClient

    seen = []
    original = httpx.Client
    def client(**kwargs):
        assert kwargs["trust_env"] is False
        def respond(request):
            seen.append(request)
            return httpx.Response(status)
        return original(**kwargs, transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "Client", client)
    llm = LLMClient()
    from tests._shared import saved_settings
    saved_settings(monkeypatch, tmp_path, OPENAI_COMPATIBLE_BASE_URL="https://exact-provider.invalid/api",
                   OPENAI_COMPATIBLE_API_KEY="synthetic")
    observed = transport.upstream_transport_reachable(llm, "openai-compatible::stub-model", timeout=3)
    assert bool(observed) is ready
    assert len(seen) == 1 and seen[0].method == "HEAD"
    assert str(seen[0].url) == "https://exact-provider.invalid/api"
    assert not seen[0].content and "authorization" not in seen[0].headers


def test_loopback_response_cannot_prove_upstream_recovery(monkeypatch):
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("loopback is not upstream"))
    llm = SimpleNamespace(_resolve_remote_target=lambda model: {"base_url": "http://127.0.0.1:1234/v1"})
    assert not transport.upstream_transport_reachable(llm, "vendor/model", timeout=3)


@pytest.mark.parametrize("fact", ["absent", "local", "upstream"])
def test_subscription_requires_fresh_typed_upstream_observation(monkeypatch, fact):
    from ouroboros import llm_claudexor
    now = datetime.now(timezone.utc)
    observed = (now + timedelta(seconds=1)).isoformat() if fact != "stale" else "2020-01-01T00:00:00Z"
    catalog = {"source": "codex", "observedAt": observed, "credentialProfileId": "profile-a",
               "models": [{"id": "test"}], "provenance": "fixture"}
    if fact != "absent":
        catalog["provenance"] = "local_cache" if fact == "local" else "provider_http"
    monkeypatch.setattr(llm_claudexor, "model_catalog", lambda *a, **kw: catalog)
    monkeypatch.setattr("ouroboros.model_slots.model_role_option", lambda *a, **kw: "profile-a")
    assert bool(transport.upstream_transport_reachable(None, "claudexor::codex=test", timeout=3)) is (fact == "upstream")


@pytest.mark.parametrize("route_kind", ["", "agent_session"])
def test_claudexor_control_loss_keeps_same_operation_past_read_window(tmp_path, monkeypatch, route_kind):
    from ouroboros import llm_claudexor
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    inv = llm_claudexor._ModelInvocation({"usage_model": "claudexor::codex=test"}, {}, {"timeout": 1})
    inv.operation_id, inv.invocation_id, inv.task_id, inv.root = "same-op", "same-attempt", "t", tmp_path
    inv.create_attempted = True
    now, reads = [0.0], []
    ctx = SimpleNamespace(task_id="t", _configured_subagent_route_kind=route_kind)
    waiter = SimpleNamespace(tool_context=ctx, control_reason=lambda: None)
    monkeypatch.setattr(llm_claudexor, "current_model_wait", lambda: waiter)
    monkeypatch.setattr(llm_claudexor, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda t: now.__setitem__(0, now[0]+t)))
    class Gateway:
        def get_model_operation(self, operation, **kwargs):
            reads.append(operation)
            if len(reads) <= 3: raise ClaudexorUnavailable("daemon_unreachable", "offline")
            return {"id": operation, "state": "succeeded", "dispatch": {"state": "response_received"},
                    "response": {"state": "ready", "ref": {"sha256": "exact"}}}
        def get_model_result(self, operation, **kwargs):
            assert operation == "same-op"
            return b'{"outcome":"completed","message":{"content":"same paid answer"}}'
        def create_model_operation(self, *a, **kw): pytest.fail("second model operation")
        def close(self): pass
    gateway = inv.gateway = Gateway()
    monkeypatch.setattr(llm_claudexor, "read_owned_gateway", lambda: gateway)
    monkeypatch.setattr(inv, "retain", lambda raw: None)
    answer = inv.receive()
    assert answer["message"]["content"] == "same paid answer"
    assert reads == ["same-op"] * 4 and now[0] > inv.timeout
    assert inv.operation_id == "same-op" and inv.invocation_id == "same-attempt"
    events = [json.loads(line) for line in (tmp_path / "logs/events.jsonl").read_text().splitlines()]
    assert events[-1]["detail"] == "same_model_operation_rejoined"


def test_managed_continuation_keeps_old_money_and_mints_one_new_attempt(tmp_path, monkeypatch):
    from ouroboros import usage_accounting as ua
    from tests.test_transport_death_retry import _LedgerLLM, _ledger, _loop_kwargs as ledger_kwargs
    llm = _LedgerLLM(tmp_path, lambda: httpx.ReadError("lost after dispatch"))
    observations = []
    def reachable(*args, **kwargs):
        observations.append(llm.calls)
        return {"kind": "upstream_http", "status_code": 200}
    monkeypatch.setattr(transport, "upstream_transport_reachable", reachable)
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda *args: False)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="t-death", root_task_id="t-death", global_limit_usd=100)):
        text, usage, _ = run_llm_loop(**ledger_kwargs(tmp_path, llm, []))
    assert text == "done" and llm.calls == 2 and observations == [1]
    rows = _ledger(tmp_path)
    assert [(row["state"], row["revision"]) for row in rows] == [("unresolved", 4), ("settled", 3)]
    assert rows[0]["physical_failure"]
    old, new = rows[0]["attempt_id"], rows[1]["attempt_id"]
    assert old != new
    assert usage["transport_recovery"]["previous_attempt"]["physical_attempt_id"] == old
    assert ua.usage_projection(tmp_path)["unresolved_upper_bound_usd"] == 1.0


@pytest.mark.parametrize("reported_model", ["absent", None, "test"])
@pytest.mark.parametrize("axis", ["matching", "empty", "before_wait", "source", "profile", "fingerprint", "model", "local"])
@pytest.mark.parametrize("advisory", [False, True])
def test_catalog_reachability_binds_effective_account_and_wait_start(monkeypatch, axis, reported_model, advisory):
    import time
    from ouroboros import llm_claudexor
    started = time.time() - 10
    catalog = dict(source="codex", credentialProfileId="effective-profile", accountFingerprint="account-a",
                   observedAt=datetime.fromtimestamp(started + 1, timezone.utc).isoformat(),
                   provenance="provider_http", models=[{"id": "test"}])
    if advisory:
        catalog.update(models=[], admission={"requestedModel": "test", "inventoryAbsence": "advisory"})
    if axis == "before_wait": catalog["observedAt"] = datetime.fromtimestamp(started - 1, timezone.utc).isoformat()
    if axis == "source": catalog["source"] = "foreign"
    if axis == "profile": catalog["credentialProfileId"] = "foreign"
    if axis == "fingerprint": catalog["accountFingerprint"] = "foreign"
    if axis == "model":
        catalog["models"] = [{"id": "foreign"}]
        if advisory: catalog["admission"]["requestedModel"] = "foreign"
    if axis == "local": catalog["provenance"] = "local_cache"
    if axis == "empty": catalog = {}
    route = {"source": "codex", "credentialProfileId": "effective-profile", "accountFingerprint": "account-a"}
    if reported_model != "absent": route["model"] = reported_model
    inv = llm_claudexor._ModelInvocation({}, {}, {})
    inv.operation_id = "old-unknown-operation"
    error = inv.error({"code": "transport_unknown", "retryable": False},
                      {"dispatch": {"state": "unknown", "route": route}}, unknown=True)
    reads = []
    def read(source, account, **kwargs):
        assert (source, account, kwargs["requested_model"]) == ("codex", "effective-profile", "test")
        reads.append(kwargs)
        return catalog
    monkeypatch.setattr(llm_claudexor, "model_catalog", read)
    result = transport.upstream_transport_reachable(None, "claudexor::codex=test", timeout=3,
        account_override="", observed_after=started,
        expected_route=error.route)
    assert bool(result) is (axis == "matching")
    assert len(reads) == 1
    assert error.route == route and error.code == "model_outcome_unknown" and not error.retryable
    assert error.operation_id == "old-unknown-operation"


@pytest.mark.parametrize("axis", ["source", "model", "profile"])
def test_explicit_unknown_operation_route_mismatch_refuses_before_catalog(monkeypatch, axis):
    from ouroboros import llm_claudexor
    route = {"source": "codex", "model": None, "credentialProfileId": "effective-profile"}
    route[{"source": "source", "model": "model", "profile": "credentialProfileId"}[axis]] = "foreign"
    monkeypatch.setattr(llm_claudexor, "model_catalog", lambda *a, **kw: pytest.fail("mismatched route was probed"))
    assert not transport.upstream_transport_reachable(None, "claudexor::codex=test", timeout=3,
        account_override="effective-profile", expected_route=route)


def test_null_reported_model_recovers_without_rewriting_unknown_custody(tmp_path, monkeypatch):
    from ouroboros import llm_claudexor
    previous = {"physical_attempt_id": "old-paid-attempt", "operation_id": "old-operation", "outcome": "unknown",
                "route": {"source": "codex", "model": None, "credentialProfileId": "profile-a",
                          "accountFingerprint": "account-a"}}
    episode = transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", outcome_custody=previous)
    budgets = []
    def catalog(source, profile, **kwargs):
        assert (source, profile, kwargs["requested_model"]) == ("codex", "profile-a", "test")
        budgets.append(kwargs["timeout_sec"])
        return {"source": source, "credentialProfileId": profile, "accountFingerprint": "account-a",
                "provenance": "provider_http",
                "observedAt": datetime.fromtimestamp(episode.started_at + 1, timezone.utc).isoformat(),
                "models": [{"id": "test"}]}
    monkeypatch.setattr(llm_claudexor, "model_catalog", catalog)
    monkeypatch.setattr("ouroboros.model_slots.task_model_binding", lambda *a, **kw: ("main", "profile-a"))
    monkeypatch.setattr(llm_claudexor, "chat_claudexor", lambda *a, **kw: pytest.fail("metadata must not generate"))
    ctx = SimpleNamespace(task_id="t", task_metadata={})
    usage, messages = {}, []
    assert transport.continue_unknown_transport(episode, llm=None, tools=SimpleNamespace(_ctx=ctx),
        messages=messages, accumulated_usage=usage, drive_logs=tmp_path, task_id="t",
        model="claudexor::codex=test", emit_progress=lambda *a, **kw: None)
    assert messages[0]["role"] == "user" and "NEW physical model attempt" in messages[0]["content"]
    assert usage["transport_recovery"]["previous_attempt"] == previous
    assert usage["transport_recovery"]["old_outcome"] == "unknown"
    assert previous["route"]["model"] is None and episode.outcome_custody == previous
    # The observation stands in front of the configured routes: the connection allowance, never the read window.
    from ouroboros.config import get_llm_transport_read_timeout_sec
    from ouroboros.llm import LLMClient
    assert budgets == [LLMClient._no_proxy_timeout().connect] and budgets[0] < get_llm_transport_read_timeout_sec()


def test_stop_before_unknown_probe_preserves_no_send_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, "transport_repeat_stop_requested", lambda *_: True)
    monkeypatch.setattr(transport, "upstream_transport_reachable", lambda *a, **kw: pytest.fail("probe after Stop"))
    assert not transport.continue_unknown_transport(transport.TransportWaitEpisode(), llm=None,
        tools=SimpleNamespace(_ctx=SimpleNamespace(task_id="t")), messages=[], accumulated_usage={},
        drive_logs=tmp_path, task_id="t", model="m", emit_progress=lambda *a, **kw: None)


@pytest.mark.parametrize("remaining", [2700.0, 3.0])
def test_upstream_head_uses_connection_window_in_every_socket_phase(monkeypatch, remaining):
    """A metadata HEAD cannot hold an unleased task for the cognition read window."""
    from ouroboros.llm import LLMClient

    requests = []
    original = httpx.Client

    def client(**kwargs):
        def respond(request):
            requests.append(request)
            return httpx.Response(200)
        return original(**kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(httpx, "Client", client)
    llm = LLMClient()
    monkeypatch.setattr(llm, "_resolve_remote_target",
                        lambda model: {"base_url": "https://exact-provider.invalid/api"})
    observed = transport.upstream_transport_reachable(llm, "vendor/model", timeout=remaining)
    assert observed["kind"] == "upstream_http" and len(requests) == 1
    assert requests[0].method == "HEAD" and not requests[0].content
    # Compare the actual HTTPX request with the established ordinary connection
    # allowance, retaining a shorter owner remainder on every socket phase.
    bound = min(remaining, llm._no_proxy_timeout(remaining).connect)
    assert requests[0].extensions["timeout"] == dict(connect=bound, read=bound, write=bound, pool=bound)


def test_unknown_policy_admits_configured_session_model_to_managed_continuation(tmp_path):
    ctx = SimpleNamespace(task_id="t", exact_model_route=True, _configured_subagent_route_kind="agent_session")
    episode = transport.reconcile_transport_wait(None, ctx, msg_present=False,
        error_kind="provider_outcome_unknown", drive_logs=tmp_path, task_id="t", model="m",
        emit_progress=lambda *a, **kw: None)
    assert episode is not None and episode.wait_cause == "provider_outcome_unknown"
    assert not episode.interactive


def _selected_recovery(monkeypatch, tmp_path, model, remote_target, respond, *, use_local, notes=None):
    import socket

    from ouroboros.llm import LLMClient

    def no_socket(*_a, **_kw):
        pytest.fail("fixture left the in-process metadata transport")

    monkeypatch.setattr(socket.socket, "connect", no_socket)
    monkeypatch.setattr(socket.socket, "connect_ex", no_socket)
    original = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(**kw, transport=httpx.MockTransport(respond)))
    llm = LLMClient(api_key="fixture-only")
    monkeypatch.setattr(llm, "_resolve_remote_target", lambda *_a, **_kw: dict(remote_target))
    monkeypatch.setattr(llm, "chat", lambda **_kw: pytest.fail("reachability must not generate"))
    previous = {"physical_attempt_id": "lost-fixture", "model": model, "outcome": "unknown"}
    episode = transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", outcome_custody=previous)
    ctx = SimpleNamespace(task_id="t", active_model=model, active_use_local=use_local, model_role="main", task_metadata={})
    messages, usage = [], {"_pending_transport_outcome": dict(previous)}
    granted = transport.continue_unknown_transport(episode, llm=llm, tools=SimpleNamespace(_ctx=ctx),
        messages=messages, accumulated_usage=usage, drive_logs=tmp_path, task_id="t", model=model,
        emit_progress=lambda text, **_kw: notes.append(text) if notes is not None else None)
    return granted, messages, usage, previous


@pytest.mark.parametrize("fault", [
    "", "no-launch", "bare-port", "other-port", "other-model", "foreign-pid", "rebound", "unavailable",
    "old-server", "embedding-mode", "wrong-type", "redirect", "malformed",
])
def test_managed_local_unknown_recovers_only_on_its_own_live_launch(monkeypatch, tmp_path, fault):
    """A selected built-in lane recovers only from its OWN endpoint, never from the remote route a model string names.

    Without our own confirmed launch on the lane's port (none, an unconfirmed binding, another port) that address is
    not even asked. With it, the exact serving process must report the lane's selected chat target, without a
    generation, and remain bound after the read. Embedding mode and gaps do not admit another attempt.
    """
    monkeypatch.setenv("LOCAL_MODEL_PORT", "18086")
    port = 18087 if fault == "other-port" else 18086
    binding = ({"context_window": None, "confirmed": False, "source": "serving_window_unobserved", "process_id": None}
               if fault == "no-launch" else {"port": port, "process_id": 13, "confirmed": fault != "bare-port"})
    manager = SimpleNamespace(serving_context_evidence=lambda **_: dict(binding))
    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda: manager)
    seen = []

    def respond(request):
        seen.append((request.method, str(request.url)))
        assert not request.content
        assert request.headers.get("authorization") == "Bearer local"
        if fault == "rebound":
            binding["process_id"] += 1
        if fault == "redirect":
            return httpx.Response(302, headers={"Location": "https://foreign.invalid/"})
        if fault == "malformed":
            return httpx.Response(200, content=b"not JSON")
        status = {"unavailable": 503, "old-server": 405}.get(fault, 200)
        return httpx.Response(status, json={
            "process_id": 14 if fault == "foreign-pid" else 13,
            "model": "other" if fault == "other-model" else "local-model",
            "chat_readiness": {"embedding-mode": "embedding_or_pooling_mode", "wrong-type": True}.get(fault, "ready"),
        })

    # This string would normally be a subscription-backed binding, but the actual
    # dispatch is built-in and ignores this spelling.
    notes = []
    granted, messages, usage, previous = _selected_recovery(monkeypatch, tmp_path, "claudexor::codex=not-used",
        {"provider": "openrouter", "base_url": "https://foreign.invalid/v1"}, respond, use_local=True, notes=notes)
    asked = fault not in ("no-launch", "bare-port", "other-port")
    assert seen == ([("GET", "http://127.0.0.1:18086/extras/measure_chat")] if asked else []), seen
    assert granted is (fault == "")
    if granted:
        recovery = usage["transport_recovery"]
        assert recovery["previous_attempt"] == previous and recovery["old_outcome"] == "unknown"
        assert recovery["connectivity"]["program"] == "llama-cpp-python"
        assert recovery["connectivity"]["model"] == "local-model"
        assert len(messages) == 1 and "unknown" in messages[0]["content"]
        assert len(notes) == 1 and "new built-in local attempt has no provider charge" in notes[0]
    else:
        assert not messages and not notes and usage["_pending_transport_outcome"] == previous


@pytest.mark.parametrize("evidence", [
    "lmstudio-llm", "lmstudio-embeddings", "lmstudio-untyped", "lmstudio-other-model", "catalog-only",
    "vllm-ready", "vllm-other-model", "vllm-render-only", "vllm-dead-engine", "vllm-no-allow",
    "llama-ambiguous-text", "llama-other-model",
])
def test_compatible_unknown_requires_the_selected_loaded_model(monkeypatch, tmp_path, evidence):
    """A compatible local server recovers only on typed evidence that the selected model generates: LM Studio's REST
    v0 listing (the docs-derived fixture) names it loaded as a generating type, so an embeddings model under the same
    id or a row without a type proves nothing; vLLM requires its model card, health and Chat Completions route.
    The real b12421 llama.cpp props and catalog do not carry a fact distinguishing generation from embedding mode.
    """
    from pathlib import Path

    seen = []
    vllm, lmstudio = evidence.startswith("vllm-"), evidence.startswith("lmstudio-")
    fixtures = Path(__file__).parent / "fixtures/server_windows"
    model, prefix, query = "fixture", "", ""
    catalog = {"object": "list", "data": [{"id": model, "object": "model"}]}
    if lmstudio:
        document = json.loads((fixtures / "lmstudio-0.4-api-v0-models.json").read_text(encoding="utf-8"))
        loaded = next(row for row in document["data"] if row["state"] == "loaded")
        model = loaded["id"]
        if evidence == "lmstudio-embeddings":
            loaded["type"] = "embeddings"
        elif evidence == "lmstudio-untyped":
            del loaded["type"]
        elif evidence == "lmstudio-other-model":
            loaded["id"] = "other"
    llama = evidence.startswith("llama-")
    if llama:
        props = json.loads((fixtures / "llama-b12421-props.json").read_text(encoding="utf-8"))
        catalog = json.loads((fixtures / "llama-b12421-v1-models.json").read_text(encoding="utf-8"))
        model = props["model_alias"] if evidence == "llama-ambiguous-text" else "other"
    if vllm:
        catalog = json.loads((fixtures / "vllm-0.33-v1-models.json").read_text(encoding="utf-8"))
        model = catalog["data"][0]["id"]
        if evidence == "vllm-other-model":
            catalog["data"][0]["id"] = "other"
        prefix, query = "/selected", "route=fixture%2Fselected"
    base_url = f"http://127.0.0.1:18087{prefix}/v1"
    if query:
        base_url += "?" + query

    def respond(request):
        seen.append(request)
        path = request.url.path.removeprefix(prefix)
        if path == "/props" and llama:
            return httpx.Response(200, json=props)
        if path == "/api/v0/models" and lmstudio:
            return httpx.Response(200, json=document)
        if path == "/v1/models":
            return httpx.Response(200, json=catalog)
        if path == "/health":
            return httpx.Response(503 if evidence == "vllm-dead-engine" else 200)
        if path == "/v1/chat/completions" and evidence != "vllm-render-only":
            return httpx.Response(405, headers={} if evidence == "vllm-no-allow" else {"Allow": "POST"})
        return httpx.Response(404)

    granted, messages, usage, previous = _selected_recovery(monkeypatch, tmp_path, f"openai-compatible::{model}",
        {"provider": "openai-compatible", "base_url": base_url, "keyless": True, "resolved_model": model},
        respond, use_local=False)
    assert seen and all(
        (r.url.scheme, r.url.host, r.url.port, r.url.query) == ("http", "127.0.0.1", 18087, query.encode())
        and r.url.path.startswith(prefix + "/") and not r.content for r in seen
    )
    requests = [(r.method, r.url.path.removeprefix(prefix)) for r in seen]
    assert all(method == "GET" or (method, path) == ("HEAD", "/v1/chat/completions") for method, path in requests)
    if llama:
        assert requests[-1] == ("GET", "/props")
        assert all(method == "GET" and path == "/api/version" for method, path in requests[:-1])
    extra = [pair for pair in requests if pair[1] in ("/v1/models", "/health", "/v1/chat/completions")]
    expected = [("GET", "/v1/models")] if vllm or evidence == "catalog-only" else []
    if vllm and evidence != "vllm-other-model":
        expected.append(("GET", "/health"))
        if evidence != "vllm-dead-engine":
            expected.append(("HEAD", "/v1/chat/completions"))
    assert extra == expected
    assert granted is (evidence in ("lmstudio-llm", "vllm-ready")), requests
    if granted:
        recovery = usage["transport_recovery"]
        assert len(messages) == 1 and recovery["previous_attempt"] == previous
        assert recovery["old_outcome"] == "unknown"
        assert recovery["connectivity"]["program"] == ("vLLM" if vllm else "LM Studio")
        assert recovery["connectivity"]["model"] == model
    else:
        assert not messages and usage["_pending_transport_outcome"] == previous


@pytest.mark.parametrize(("base_url", "granted"), [
    ("http://127.0.0.1:18087", False),
    ("http://127.0.0.1:18087/v1", True),
])
def test_lmstudio_readiness_follows_the_clients_own_api_target(monkeypatch, tmp_path, base_url, granted):
    """LM Studio's native v0 listing names a loaded generating model, but the OpenAI-compatible client composes
    every request path from the configured base: without the server's own ``/v1`` prefix its chat would go
    where the server does not serve one, so the native document cannot establish readiness. The path is read
    from the configuration; no other route is asked."""
    from pathlib import Path

    seen = []
    fixtures = Path(__file__).parent / "fixtures/server_windows"
    document = json.loads((fixtures / "lmstudio-0.4-api-v0-models.json").read_text(encoding="utf-8"))
    model = next(row for row in document["data"] if row["state"] == "loaded")["id"]

    def respond(request):
        seen.append(request)
        if request.url.path == "/api/v0/models":
            return httpx.Response(200, json=document)
        return httpx.Response(404)

    allowed, messages, usage, previous = _selected_recovery(monkeypatch, tmp_path, f"openai-compatible::{model}",
        {"provider": "openai-compatible", "base_url": base_url, "keyless": True, "resolved_model": model},
        respond, use_local=False)
    assert allowed is granted
    paths = [(r.method, r.url.path) for r in seen]
    assert paths[-1] == ("GET", "/api/v0/models")  # the server's own document was read
    assert not [pair for pair in paths if pair[1] in ("/v1/models", "/health", "/v1/chat/completions")]
    if granted:
        recovery = usage["transport_recovery"]
        assert recovery["connectivity"]["program"] == "LM Studio"
        assert recovery["connectivity"]["model"] == model
    else:
        assert not messages and usage["_pending_transport_outcome"] == previous


@pytest.mark.parametrize("fault", ["", "wrong_model", "loading", "proxy", "cloud", "redirect", "wrong_capability", "llamacpp"])
def test_local_model_recovery_requires_fresh_ollama_and_model(monkeypatch, fault):
    from ouroboros.llm import LLMClient
    requests = []
    original = httpx.Client
    def respond(request):
        requests.append(request)
        path = request.url.path
        if fault == "redirect": return httpx.Response(302, headers={"location": "https://example.invalid/"})
        if fault == "loading": return httpx.Response(503)
        if fault == "llamacpp":
            return httpx.Response(200, json={"default_generation_settings": {}}) if path == "/props" else httpx.Response(404)
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.16"} if fault != "proxy" else {})
        if path == "/api/show":
            assert json.loads(request.content)["model"] == "fixture-model"
            if fault == "wrong_model": return httpx.Response(404)
            return httpx.Response(200, json={"model_info": {"general.architecture": "qwen35"},
                "capabilities": "not completion" if fault == "wrong_capability" else ["completion", "tools"],
                **({"remote_host": "https://ollama.com", "remote_model": "fixture"} if fault == "cloud" else {})})
        return httpx.Response(404)
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(**kw, transport=httpx.MockTransport(respond)))
    llm = LLMClient()
    monkeypatch.setattr(llm, "_resolve_remote_target", lambda model: {"provider": "openai-compatible",
        "resolved_model": "fixture-model", "keyless": True, "base_url": "http://127.0.0.1:18080/v1"})
    result = transport.upstream_transport_reachable(llm, "openai-compatible::fixture-model", timeout=2)
    expected = fault == ""
    assert bool(result) is expected
    if expected:
        assert result["program"] == "ollama" and result["model"] == "fixture-model"
        assert result["kind"] == "local_model_server" and result["observed_at"]
    assert all(r.method == "GET" or (r.method == "POST" and r.url.path == "/api/show") for r in requests)
