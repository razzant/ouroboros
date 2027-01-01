"""Owner decisions 1A/2A (#1407/#1409), 1A as amended on 2026-11-11: an acting primary's lost
answer gets its own observed continuation first, then the configured routes and the wait; one
recovery for direct and queued turns, typed unknown eligibility, and model-owned return to the primary.

Real round loop, round dispatcher and physical-attempt ledger; only each model's socket is
scripted, so the ledger proves which physical attempts existed and under which identity.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

import ouroboros.loop as loop_mod
import ouroboros.loop_transport as loop_transport
from ouroboros import owner_mailbox
from ouroboros import usage_accounting as ua
from ouroboros.loop import run_llm_loop
from ouroboros.loop_model_call import _route_candidates
from ouroboros.loop_routes import walk_route_hold
from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
from ouroboros.primary_route_observation import route_facts_text, untold_reason
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.tools.control_runtime import _switch_model
from ouroboros.tools.registry import ToolRegistry
from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
from tests._native_model_testing import CLAUDE, ROUTE, _bounded_creates, _ends, _ends_unoffered, _lost, result
from tests._native_model_testing import claude as claude  # noqa: F401 - fixture
from tests._native_model_testing import setup as gateway_fixture
from tests.test_transport_death_retry import _events, _ledger
from tests._usage_store_testing import dispatched_attempts
from tests._shared import saved_settings

setup = gateway_fixture
PRIMARY = "primary/model"


def _death():
    return httpx.ReadError("socket died after dispatch")


def _unreadable():
    """An accepted operation that could not be READ: it may still finish."""
    error = RuntimeError("model control link lost")
    error.same_operation_recoverable = True
    return error


class _RouteLLM:
    """Every chat() is a REAL physical attempt; its send follows the script of the model it targets."""

    def __init__(self, root, **scripts):
        self.root, self.sent = root, []
        self.scripts = {model: list(steps) for model, steps in scripts.items()}
        self.connection_revisions, self.sent_revisions = {}, []

    def default_model(self):
        return PRIMARY

    def chat(self, **kwargs):
        model = kwargs["model"]
        self.sent.append((model, [dict(row) for row in kwargs["messages"]]))
        revision = self.connection_revisions.get(model, "")
        self.sent_revisions.append(revision)
        steps = self.scripts.get(model) or []
        step = steps.pop(0) if steps else None

        def send():
            if isinstance(step, tuple):
                return step
            if step is not None:
                error = step()
                if isinstance(error, httpx.HTTPError):
                    raise RuntimeError("Connection error.") from error
                raise error
            return {"content": "ok"}

        request = ua.AttemptRequest(model=model, provider=getattr(self, "providers", {}).get(model, "openrouter"),
                                    reservation_usd=1.0, drive_root=self.root,
                                    connection_revision=revision,
                                    task_id="t-1a", root_task_id="t-1a", source="test.unknown_fallback_first")
        reply = ua.execute_physical_attempt(
            request, send, extractor=lambda _resp: ({"prompt_tokens": 1, "completion_tokens": 1}, 0.01, True))
        if isinstance(reply, tuple):
            return reply
        return {"role": "assistant", "content": f"answer from {model}"}, {"prompt_tokens": 1, "completion_tokens": 1}


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY, raising=False)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
    # A lost answer opens the round's wait. Its entry step returns at once here and the upstream is
    # not observed unless a test says so, so the round goes on to its configured routes.
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: {})
    (root / "state").mkdir(parents=True)
    return root


REACHED = {"kind": "upstream_http", "status_code": 200}


def _observe(monkeypatch, fact):
    """The wait's steps and upstream observations of one run, the observations answering ``fact``."""
    probes, sleeps = [], []
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **kw: probes.append(kw) or fact)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda seconds, _wake: sleeps.append(seconds) or False)
    return probes, sleeps


def _run(tmp_path, llm, *, direct=False, notes=None, event_queue=None, task_type="", deadline_at=None,
         exact=False, timed_control=False, prior=()):
    from ouroboros.model_wait import task_model_wait_scope

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.is_direct_chat = direct
    scope = nullcontext()
    if exact:
        registry._ctx.exact_model_route = True
        registry._ctx._configured_subagent_route_kind = "api_model"
        registry._ctx.task_model_override = llm.default_model()
    if exact or timed_control:
        from tests._budget_pause_exact_helpers import _running_row

        _running_row(tmp_path, "t-1a")  # the bound waiter checks the task's real Pause authority
        _running_row(llm.root, "t-1a")
        task = {"id": "t-1a", "type": "task", **({"parent_task_id": "parent"} if exact else {})}
        scope = task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=event_queue,
                                      worker_slot_held=False, owner_control=lambda: "")
    if deadline_at is not None:
        registry._ctx.task_metadata = {"deadline_at": deadline_at}
    notes = [] if notes is None else notes
    with ua.usage_scope(ua.UsageScope(drive_root=llm.root, task_id="t-1a", root_task_id="t-1a", global_limit_usd=100)), scope as waiter:
        if waiter is not None:
            waiter.tool_context = registry._ctx
            registry._ctx.model_wait_context = waiter
        text, usage, trace = run_llm_loop(
            messages=[*prior, {"role": "user", "content": "go"}], tools=registry, llm=llm, drive_logs=tmp_path,
            emit_progress=lambda text, *, incident=None, **_kw: notes.append(text), incoming_messages=__import__("queue").Queue(),
            task_id="t-1a", drive_root=tmp_path, event_queue=event_queue, task_type=task_type)
    return text, usage, trace, registry


def _notices(messages):
    return [row["content"] for row in messages if "[Transport recovery]" in str(row.get("content"))]


# -- 1A as amended: the acting primary is asked once more, then the configured route -------------


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("then", ["answers", "is_lost_again", "fails_otherwise", "is_not_observed"])
def test_a_lost_answer_asks_the_acting_primary_once_before_the_configured_route(data_root, tmp_path, monkeypatch,
                                                                                direct, then):
    """One lost answer is evidence about an attempt, not its route. After the wait's entry step and one
    upstream observation the primary gets ONE new attempt under a new identity. A missed observation, another
    lost answer or a refusal walks the configured route on the same pass (a cut reply keeps its own ladder): no
    second wait step stands in front of it, and the lost attempt keeps its own row and cost throughout."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    probes, sleeps = _observe(monkeypatch, {} if then == "is_not_observed" else REACHED)
    script = {"answers": [_death], "is_lost_again": [_death, _death], "is_not_observed": [_death],
              "fails_otherwise": [_death, lambda: RuntimeError("HTTP 400 bad request")]}[then]
    llm, notes = _RouteLLM(data_root, **{PRIMARY: script}), []
    text, usage, _trace, _registry = _run(tmp_path, llm, direct=direct, notes=notes)

    spare = [] if then == "answers" else ["fb/one"]
    assert [model for model, _messages in llm.sent] == [PRIMARY] * (len(script) + (not spare)) + spare
    assert text == f"answer from {(spare or [PRIMARY])[0]}"
    assert len(probes) == len(sleeps) == 1, "one entry step and one observation; the walk waits for nothing more"
    rows = _ledger(data_root)
    assert (rows[0]["state"], rows[0]["revision"]) == ("unresolved", 4) and rows[0]["physical_failure"]
    assert len({row["attempt_id"] for row in rows}) == len(rows) == len(llm.sent)
    old = rows[0]["attempt_id"]
    # In this harness a raised send leaves its row unresolved too: the lost attempt's dollar is never released.
    assert ua.usage_projection(data_root)["unresolved_upper_bound_usd"] == float(len(script))
    notices = _notices(llm.sent[-1][1])
    granted, walked = "Upstream connectivity is available again.", "the host is trying a configured alternative."
    assert old in notices[0] and (walked if then == "is_not_observed" else granted) in notices[0]
    if then == "is_lost_again":  # each new generation names the attempt it follows
        assert len(notices) == 2 and rows[1]["attempt_id"] in notices[1] and walked in notices[1]
    else:
        assert len(notices) == 1 and "fb/one" not in notices[0], "a try, naming no route the send might not use"
    assert usage["transport_recovery"]["previous_attempt"]["physical_attempt_id"] == rows[
        1 if then == "is_lost_again" else 0]["attempt_id"]
    grant, spare_answered = ("recovered", "new_attempt_after_unknown_outcome"), ("ended", "configured_route_answered")
    assert [(row["phase"], row.get("detail", "")) for row in _events(tmp_path, "network_wait")] == [
        ("entered", ""), ("waiting", ""), *{
            "answers": [grant],
            "is_lost_again": [grant, ("continued", "continuation_outcome_unknown"), spare_answered],
            "fails_otherwise": [grant, spare_answered],  # the original wait now spans the entire walk
            "is_not_observed": [("continued", "upstream_not_observed"), spare_answered]}[then]]
    # Only an observed upstream is announced as restored: the spare's answer says nothing about the primary.
    assert sum("endpoint reachable" in note.lower() for note in notes) == (then != "is_not_observed")
    assert not any("connection restored after" in note.lower() for note in notes)


def test_repeated_unknowns_move_on_through_the_configured_routes(data_root, tmp_path, monkeypatch):
    """An eligible unknown on a candidate moves on too; each new generation names the attempt it follows."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one,fb/two")
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], "fb/one": [_death]})
    text, _usage, _trace, _registry = _run(tmp_path, llm, direct=True)

    assert text == "answer from fb/two"
    assert [model for model, _messages in llm.sent] == [PRIMARY, "fb/one", "fb/two"]
    first, second, _third = (row["attempt_id"] for row in dispatched_attempts(data_root))
    notices = _notices(llm.sent[-1][1])
    assert len(notices) == 2 and first in notices[0] and second in notices[1]


@pytest.mark.parametrize("second_observation", ["missed", "reached"])
def test_recovery_continues_during_an_existing_primary_outage(data_root, tmp_path, monkeypatch, second_observation):
    """The primary's own step misses and its configured route loses an answer too: the same episode paces what
    follows, the route again or the primary's new attempt, and each lost attempt is named once."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    probes, sleeps, facts = [], [], iter([{}, REACHED if second_observation == "reached" else {}])
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda _llm, model, **kw: probes.append((model, kw["expected_route"])) or next(facts))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep",
                        lambda seconds, _wake: sleeps.append(seconds) or False)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], "fb/one": [_death]})
    text, usage, _trace, _ctx = _run(tmp_path, llm, direct=True)
    answered = PRIMARY if second_observation == "reached" else "fb/one"
    assert text == f"answer from {answered}"
    assert [model for model, _ in llm.sent] == [PRIMARY, "fb/one", answered]
    assert len(probes) == len(sleeps) == 2  # the primary's own step, then the same episode paces recovery
    assert [model for model, _route in probes] == [PRIMARY, PRIMARY]
    assert not any(route for _model, route in probes)  # never apply the fallback's binding to the primary's probe
    assert usage["transport_recovery"]["old_outcome"] == "unknown"
    rows = _ledger(data_root)
    assert [row["state"] for row in rows].count("unresolved") == 2
    notices = _notices(llm.sent[-1][1])
    assert len(notices) == 2 and rows[0]["attempt_id"] in notices[0] and rows[1]["attempt_id"] in notices[1]


@pytest.mark.parametrize("primary,ceiling_route_answers", [
    (PRIMARY, False), (PRIMARY, True), ("openai/gpt-5.6-luna", False),
])
def test_a_ceiling_routes_tool_fit_stays_only_where_its_notice_stays(data_root, tmp_path, monkeypatch, primary,
                                                                     ceiling_route_answers):
    """A direct-OpenAI candidate fits its own copy of the acting list and writes its notice into its own transcript
    copy (``loop_model_call._fallback_rows``): if it answers, both are adopted; if it fails, the copy goes and the fit
    with it, in the same family too, so the next route sends the whole list and reads no notice."""
    from ouroboros import provider_models

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai::fb-direct,fb/two")
    # A ceiling under the acting list: Low/Max start with the standing seed (49 tools; 52 with sessions), below the old 100.
    ceiling_limit = 30
    monkeypatch.setitem(provider_models.PROVIDER_TOOL_SCHEMA_LIMITS, "openai", ceiling_limit)
    llm = _RouteLLM(data_root, **{primary: [_death], "openai::fb-direct": [] if ceiling_route_answers else [_death]})
    llm.default_model = lambda: primary
    original, sent = llm.chat, []

    def chat(**kwargs):
        sent.append((kwargs["model"], len(kwargs["tools"] or []), "tool schemas in one request" in str(kwargs["messages"])))
        return original(**kwargs)

    llm.chat = chat
    text, _usage, _trace, registry = _run(tmp_path, llm, direct=True)
    (_primary, whole, _), (ceiling, fitted, told), *rest = sent
    assert ceiling == "openai::fb-direct" and whole > ceiling_limit and fitted == ceiling_limit and told
    left_out = getattr(registry._ctx, "_route_left_out_tool_names", None) or set()
    if ceiling_route_answers:
        assert text == "answer from openai::fb-direct" and not rest and len(left_out) == whole - ceiling_limit
    else:  # cross-family or same-family: no route inherits a failed trial's narrowing
        assert text == "answer from fb/two" and rest == [("fb/two", whole, False)] and not left_out


def _http_refusal(status, *, code=None, retry_after=None):
    error = RuntimeError("provider refusal")
    error.status_code = status
    response_kwargs = {}
    if code is not None:
        error.body = {"error": {"code": code, "message": "fixture refusal"}}
        response_kwargs["json"] = error.body
    error.response = httpx.Response(
        status, headers={} if retry_after is None else {"Retry-After": str(retry_after)},
        request=httpx.Request("POST", "https://fixture.invalid/v1/chat/completions"),
        **response_kwargs,
    )
    return error


def _redial_clock(monkeypatch, llm, *, during_sleep=None):
    """Advance only the wait clocks; witness when the provider is actually asked."""
    from ouroboros import failure_classification, loop_llm_call

    elapsed, epoch = 0.0, float(int(time.time()))
    sent_at, waits = [], []
    clock = SimpleNamespace(monotonic=lambda: elapsed, time=lambda: epoch + elapsed)
    monkeypatch.setattr(loop_transport, "time", clock)
    monkeypatch.setattr(failure_classification, "time", clock)
    monkeypatch.setattr(loop_llm_call, "time", clock)

    def sleep(seconds, wake):
        nonlocal elapsed
        waits.append(seconds)
        assert len(waits) <= 40, (waits, sent_at)
        if during_sleep is not None and (early := during_sleep(elapsed, seconds)) is not None:
            elapsed += early
            if wake():
                return True
            seconds -= early
        elapsed += seconds
        return False

    chat = llm.chat

    def timed_chat(**kw):
        sent_at.append(elapsed)
        return chat(**kw)

    clock.sleep = lambda seconds: sleep(seconds, lambda: False)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", sleep)
    monkeypatch.setattr(llm, "chat", timed_chat)
    return sent_at, waits


def _dispatch_deadline(monkeypatch, seconds):
    from ouroboros import deadline_utils
    from ouroboros.config import get_finalization_grace_sec

    clock = loop_transport.time
    monkeypatch.setattr(deadline_utils, "time", clock)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock.time(), timezone.utc))
    return datetime.fromtimestamp(clock.time() + get_finalization_grace_sec() + seconds, timezone.utc).isoformat()


def _write_mail(root, kind, text):
    """One arrival for the running work, as its own writer leaves it in the mailbox; returns the words the model reads."""
    if kind == "hurry":
        from ouroboros.owner_hurry import HURRY_WORDS

        assert owner_mailbox.write_owner_message(root, "owner_hurry", "t-1a", msg_id="hurry-attempt:1:press",
                                                 kind=owner_mailbox.KIND_HURRY)
        return HURRY_WORDS
    if kind == "owner":
        assert owner_mailbox.write_owner_message(root, text, "t-1a", msg_id="owner-words")
    elif kind == "peer":
        assert owner_mailbox.write_task_message(root, text, "t-1a", source_task_id="peer-1", provenance="peer_task",
                                                msg_id="peer-note")
    else:  # a place's event: one that wakes this work, or context for its next request
        assert owner_mailbox.write_task_message(
            root, text, "t-1a", source_task_id=f"arrival-{kind}", provenance="place_event", msg_id=f"place-event:{kind}",
            place_arrival={"source_event_id": kind, "message": {}, "wake": {"waking_place": True, "context_place": False}[kind]})
    return text


def test_free_probe_misses_keep_the_episode_backoff_after_a_lost_answer(data_root, tmp_path, monkeypatch):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    llm = _RouteLLM(data_root, **{PRIMARY: [_death]})
    sent_at, _waits = _redial_clock(monkeypatch, llm)
    probes, notices = [], []

    def observe(*_a, **_kw):
        probes.append(loop_transport.time.monotonic())
        return REACHED if len(probes) == 6 else {}

    class TimedNotes(list):
        def append(self, text):
            super().append(text)
            notices.append((loop_transport.time.monotonic(), text))

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", observe)
    text, usage, _, _ = _run(tmp_path, llm, notes=TimedNotes())
    assert probes == [4, 12, 28, 60, 120, 180]
    assert sent_at == [0, 180] and text == f"answer from {PRIMARY}" and not usage.get("reason_code")
    lost, accepted = _ledger(data_root)
    assert lost["state"] == "unresolved" and lost.get("cost_usd") is None and not lost.get("cost_final")
    assert accepted["state"] == "settled"
    progress = [(at, note) for at, note in notices if "lost answer" in note]
    assert progress and all("1 lost answer" in note and "unknown" in note.lower() for _, note in progress)
    for at, note in progress:
        assert sum(text == note and at <= later < at + 30 for later, text in progress) == 1


def test_one_fallback_walk_can_add_two_distinct_lost_answers(data_root, tmp_path, monkeypatch):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="fb/one,fb/two,fb/refuses")
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], "fb/one": [_death], "fb/two": [_death],
                                  "fb/refuses": [lambda: _http_refusal(400)]})
    facts = iter([{}, REACHED])
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: next(facts))
    sent_at, _waits = _redial_clock(monkeypatch, llm)
    notes = []
    text, usage, _, _ = _run(tmp_path, llm, notes=notes)
    assert [model for model, _ in llm.sent] == [PRIMARY, "fb/one", "fb/two", "fb/refuses", PRIMARY]
    assert sent_at == [0, 4, 4, 4, 20] and text == f"answer from {PRIMARY}" and not usage.get("reason_code")
    losses = [row for row in _events(tmp_path, "llm_api_error") if row["error_kind"] == "provider_outcome_unknown"]
    rows = _ledger(data_root)
    assert len(rows) == 5 and [row["physical_attempt_id"] for row in losses] == [r["attempt_id"] for r in rows[:3]]
    assert len({row["round_id"] for row in losses}) == 1
    assert re.findall(r"\b(\d+) lost answers?\b", "\n".join(notes))[-1] == "3"


@pytest.mark.parametrize("status,kind,next_route", [
    (400, "bad_request", "primary"),
    (403, "content_filter", "primary"),
    (401, "auth_error", "primary"),
    (503, "provider_transient", "spare-overload-clears"),
    (400, "bad_request", "same-spare-after-new-loss"),
    (400, "bad_request", "new-spare"),
    (401, "auth_error", "repaired-connection"),
])
def test_missed_probes_dont_repeat_a_refused_spare_for_the_same_loss(data_root, tmp_path, monkeypatch, status, kind, next_route):
    """Misses keep waiting instead of buying the same rejected fallback or giving up.

    A transient failure, a new loss or a changed binding leaves a useful next attempt.
    """
    from ouroboros import route_health

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "1")
    probes = []
    revision = f"api:openrouter#{'1' * 32}"

    def observe(*_a, **_kw):
        probes.append(len(sent_at))
        if len(probes) == 3 and next_route == "new-spare":
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one,fb/two")
        if len(probes) == 3 and next_route == "repaired-connection":
            llm.connection_revisions["fb/one"] = f"api:openrouter#{'2' * 32}"
        return REACHED if len(probes) >= 3 and next_route in {"primary", "same-spare-after-new-loss"} else {}

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", observe)
    lost_on_primary = [_death, _death] if next_route == "same-spare-after-new-loss" else [_death]
    llm = _RouteLLM(data_root, **{PRIMARY: lost_on_primary, "fb/one": [
        lambda: _http_refusal(status, code="content_filter" if status == 403 else None)]})
    if next_route == "repaired-connection":
        llm.connection_revisions["fb/one"] = revision
        monkeypatch.setattr(route_health, "live_connection_revision_key",
                            lambda model, **_kw: llm.connection_revisions.get(model, ""))
    sent_at, _waits = _redial_clock(monkeypatch, llm)
    text, usage, trace, _ = _run(tmp_path, llm)
    expected = {
        "primary": [PRIMARY, "fb/one", PRIMARY],
        "same-spare-after-new-loss": [PRIMARY, "fb/one", PRIMARY, "fb/one"],
        "new-spare": [PRIMARY, "fb/one", "fb/two"],
        "spare-overload-clears": [PRIMARY, "fb/one", "fb/one"],
        "repaired-connection": [PRIMARY, "fb/one", "fb/one"],
    }[next_route]
    if kind == "content_filter":
        # Under unified content-refusal rules, a content_filter refusal beside a lost answer ends the round
        # cleanly on provider_outcome_unknown_no_resend without re-dialing primary.
        assert [model for model, _ in llm.sent] == [PRIMARY, "fb/one"]
        assert ("fb/one", kind) in _api_errors(tmp_path)
        assert usage.get("reason_code") == "provider_unavailable"
        assert usage.get("_pending_transport_outcome")
        return
    assert [model for model, _ in llm.sent] == expected
    assert probes[:2] == [1, 2] and sent_at[2] > sent_at[1]
    if next_route != "spare-overload-clears":
        assert probes == [1, 2, 2]
    assert ("fb/one", kind) in _api_errors(tmp_path)
    assert text == f"answer from {expected[-1]}" and not usage.get("reason_code")
    assert "forced_finalization" not in trace
    rows = _ledger(data_root)
    assert len({row["attempt_id"] for row in rows}) == len(rows) == len(expected)
    assert rows[0]["state"] == "unresolved" and rows[0].get("cost_usd") is None and not rows[0].get("cost_final")
    assert rows[-1]["state"] == "settled" and rows[-1]["cost_usd"] == 0.01 and rows[-1]["cost_final"] is True
    if next_route == "repaired-connection":
        assert next(r for r in usage["llm_call_refs"] if r.get("status_code") == 401)["connection_revision"] == revision


def test_unsent_redials_with_sent_fallbacks_keep_the_original_unknown(data_root, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)

    def unsent():
        return httpx.ConnectError("connection refused")

    llm = _RouteLLM(data_root, **{PRIMARY: [_death, unsent, unsent], "fb/one": [lambda: _http_refusal(400)]})
    _redial_clock(monkeypatch, llm)
    notes = []
    text, usage, trace, _ = _run(tmp_path, llm, notes=notes)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one", PRIMARY, PRIMARY]
    assert text == f"answer from {PRIMARY}" and "forced_finalization" not in trace
    rows = _ledger(data_root)
    assert rows[0]["state"] == "unresolved" and rows[0].get("cost_usd") is None and not rows[0].get("cost_final")
    assert [row["state"] for row in rows[1::2]] == ["released", "released"]
    assert rows[-1]["state"] == "settled" and rows[-1]["cost_usd"] == 0.01 and rows[-1]["cost_final"] is True
    notices = _notices(llm.sent[-1][1])
    assert any(rows[0]["attempt_id"] in line for line in notices)
    assert not any("2 lost answers" in line for line in notes)
    assert any("1 lost answer" in line and "unknown" in line.lower() for line in notes)


def _assert_direct_stop(text, usage, trace, registry, *, lost):
    assert trace["forced_finalization"]["source"] == "owner_stopped_direct_turn"
    assert (usage["execution_status"], usage["reason_code"]) == ("failed", REASON_OWNER_REQUESTED_FINALIZATION)
    assert registry._ctx._skip_post_task_synthesis is True
    stop_line, *details = text.lower().splitlines()
    assert "stopped this chat turn" in stop_line and "lost answer" not in stop_line
    lost_phrase = f"{lost} lost {'answer' if lost == 1 else 'answers'}"
    assert any(lost_phrase in line and "cost" in line and "unknown" in line for line in details)


@pytest.mark.parametrize("stop", [True, False], ids=["stop-keeps-loss", "retry-only-spare"])
def test_new_transport_episode_does_not_forget_a_lost_answer(data_root, tmp_path, monkeypatch, stop):
    """A refused A stays held while 503 and then a released B leave B eligible for a later walk."""
    from ouroboros import loop_llm_call

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *a, **kw: True)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)

    llm = _RouteLLM(data_root, **{PRIMARY: [_death, lambda: _http_refusal(400)],
                                  "fb/one": [lambda: _http_refusal(503), lambda: httpx.ConnectError("connection refused")]})

    def stop_later_wait(_now, _seconds):
        if stop and len(llm.sent) == 4:
            assert owner_mailbox.write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, "t-1a",
                                                      msg_id="stop-later-wait", kind=owner_mailbox.KIND_FINALIZE_NOW)
            return 0.0
        return None

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=stop_later_wait)
    text, usage, trace, registry = _run(tmp_path, llm, direct=True)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one", "fb/one"] + ([] if stop else ["fb/one"])
    assert [row.get("failure_code") for row in usage["llm_call_refs"][:4]] == [
        "provider_outcome_unknown", "bad_request", "provider_transient", "transport_unavailable"]
    rows = _ledger(data_root)
    assert len(rows) == len(sent_at) and rows[0]["state"] == "unresolved" and rows[3]["state"] == "released"
    if stop:
        _assert_direct_stop(text, usage, trace, registry, lost=1)
        assert usage["_pending_transport_outcome"]["physical_attempt_id"] == rows[0]["attempt_id"]
    else:
        assert sent_at[-1] > sent_at[3] and rows[-1]["state"] == "settled"
        assert text == "answer from fb/one" and not usage.get("reason_code") and "forced_finalization" not in trace


@pytest.mark.parametrize("lost_on", ["primary", "fallback"])
def test_retry_after_survives_a_loss_and_mail_during_the_wait(data_root, tmp_path, monkeypatch, lost_on):
    """No arrival shortens the server's own minimum: neither a peer's note nor what ends a lost answer's own pause."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    busy = _http_refusal(503)
    busy.retry_after_sec = 120
    initial_loss = lost_on == "primary"
    llm = _RouteLLM(data_root, **{PRIMARY: [_death] * initial_loss + [lambda: busy],
                                  "fb/one": [lambda: _http_refusal(400)] if initial_loss else [_death]})
    kinds = ("peer", "owner", "waking_place", "hurry")
    mail, arrivals = [], []

    def during_sleep(now, seconds):
        if len(arrivals) == len(kinds) or len(llm.sent) < 2 + initial_loss:
            return None
        arrives_at = sent_at[int(initial_loss)] + 5 * (len(arrivals) + 1)
        if now + seconds < arrives_at:
            return None
        kind = kinds[len(arrivals)]
        mail.append(_write_mail(tmp_path, kind, f"Keep the saved notes in your report ({kind})."))
        arrivals.append(arrives_at)
        return max(0.0, arrives_at - now)

    sent_at, _waits = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    text, usage, _, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY] * (1 + initial_loss) + ["fb/one", PRIMARY]
    assert text == f"answer from {PRIMARY}" and not usage.get("reason_code")
    busy_at = sent_at[int(initial_loss)]
    assert arrivals == [busy_at + 5 * n for n in (1, 2, 3, 4)] and sent_at[-1] >= busy_at + 120
    assert all(letter in json.dumps(llm.sent[-1][1]) for letter in mail)
    errors = _api_errors(tmp_path)
    lost, = (row for row in errors if row[1] == "provider_outcome_unknown")
    assert lost[0] == (PRIMARY if initial_loss else "fb/one")
    assert (PRIMARY, "provider_transient") in errors
    rows = _ledger(data_root)
    assert len(rows) == len(sent_at) and rows[-1]["state"] == "settled"


@pytest.mark.parametrize("status", [503, 429], ids=["overload", "rate-limit"])
def test_retry_after_without_a_loss_still_waits_then_answers(data_root, tmp_path, monkeypatch, status):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    llm = _RouteLLM(data_root, **{PRIMARY: [lambda: _http_refusal(status, retry_after=120)]})
    sent_at, _waits = _redial_clock(monkeypatch, llm)
    text, usage, _, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY] and sent_at == pytest.approx([0, 120])
    assert len(_ledger(data_root)) == 2 and text == f"answer from {PRIMARY}" and "transport_recovery" not in usage


@pytest.mark.parametrize("move_at", [4, 79], ids=["request-in-flight", "45-seconds-of-retry-after-left"])
def test_retry_after_from_a_displaced_connection_cannot_hold_the_new_revision(data_root, tmp_path, monkeypatch, move_at):
    from ouroboros import route_health

    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    old, new = (f"api:openrouter#{digit * 32}" for digit in "12")

    def refuse_after_revision_changed():
        # The attempt took its binding before this callback: the change happens while it is in flight.
        if move_at == 4:
            llm.connection_revisions[PRIMARY] = new
        return _http_refusal(503, retry_after=120)

    llm = _RouteLLM(data_root, **{PRIMARY: [_death, refuse_after_revision_changed]})
    llm.connection_revisions[PRIMARY] = old
    monkeypatch.setattr(route_health, "live_connection_revision_key",
                        lambda model, **_kw: llm.connection_revisions.get(model, ""))

    def during_sleep(now, seconds):
        if move_at == 79 and llm.connection_revisions[PRIMARY] == old and now <= move_at <= now + seconds:
            llm.connection_revisions[PRIMARY] = new
            return move_at - now
        return None

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    notes = []
    text, usage, _, _ = _run(tmp_path, llm, notes=notes)
    assert sent_at[:2] == [0, 4] and len(sent_at) == len(_ledger(data_root)) == 3
    if move_at == 79:
        assert sent_at[-1] == 79
    else:
        assert 12 <= sent_at[-1] < 124
    loss, busy, _ = usage["llm_call_refs"]
    assert (loss["failure_code"], busy["status_code"]) == ("provider_outcome_unknown", 503)
    assert llm.sent_revisions == [old, old, new] and busy["connection_revision"] == old
    assert text == f"answer from {PRIMARY}" and any("1 lost answer" in line for line in notes)


@pytest.mark.parametrize("route,main_moves", [
    (f"openrouter::{PRIMARY}", False), (f"openrouter::{PRIMARY}", True), (f"openrouter@other::{PRIMARY}", False),
], ids=["spare-spelled-in-full", "main-respelled-mid-wait", "another-connection-goes-at-once"])
def test_retry_after_holds_one_destination_under_both_its_spellings(data_root, tmp_path, monkeypatch, route, main_moves):
    """``vendor/m`` and ``openrouter::vendor/m`` are one destination: neither the walk nor a moved Main asks it early."""
    from ouroboros.model_slots import _main_model

    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL=PRIMARY, USE_LOCAL_MAIN=False,
                   OUROBOROS_MODEL_FALLBACKS="" if main_moves else route)
    probes, moved = [], []
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda _llm, model, **_kw: probes.append((loop_transport.time.monotonic(), model)) or REACHED)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death, lambda: _http_refusal(503, retry_after=40)]})
    monkeypatch.setattr(llm, "default_model", _main_model)

    def during_sleep(now, seconds):
        if main_moves and not moved and now <= 14 <= now + seconds:
            saved_settings(monkeypatch, data_root, OUROBOROS_MODEL=route)
            moved.append(14)
            return 14 - now
        return None

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    text, _, _, _ = _run(tmp_path, llm, task_type="task", timed_control=True)
    other = "@" in route
    last = route if main_moves or other else PRIMARY
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, last]
    assert sent_at == pytest.approx([0, 4, 4 if other else 44]) and moved == [14] * main_moves
    assert probes == [(4, PRIMARY)] and len(_ledger(data_root)) == 3 and text == f"answer from {last}"


@pytest.mark.parametrize("after_loss", [False, True], ids=["bounded-inline", "no-new-episode-after-loss"])
def test_short_retry_after_respects_the_exact_child_rail(data_root, tmp_path, monkeypatch, after_loss):
    """A short delay stays in the child's bounded burst. Spending it opens no wait and buys no recap."""
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "3")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)

    def busy():
        return _http_refusal(503, retry_after=20)

    # Exhaust the burst. The next send, whether retry or recap, would succeed.
    llm = _RouteLLM(data_root, **{PRIMARY: [_death] * after_loss + [busy] * 3})
    sent_at, _waits = _redial_clock(monkeypatch, llm)
    text, usage, trace, _ = _run(tmp_path, llm, exact=True)
    assert sent_at == ([0, 4, 24, 44] if after_loss else [0, 20, 40])
    assert len(_ledger(data_root)) == len(sent_at) and text != f"answer from {PRIMARY}"
    assert [row.get("status_code") for row in usage["llm_call_refs"][-3:]] == [503] * 3
    # Identical send times alone cannot distinguish an inline burst from restarts of the wait.
    errors = [(row["error_kind"], row["attempt"]) for row in _events(tmp_path, "llm_api_error")]
    assert errors == [("provider_outcome_unknown", 1)] * after_loss + [("provider_transient", n) for n in (1, 2, 3)]
    assert [row["phase"] for row in _events(tmp_path, "network_wait")] == [
        "entered", "waiting", "recovered", "ended"] * after_loss
    assert trace["forced_finalization"]["source"] == "retry_wall_exhausted_no_repay"


@pytest.mark.parametrize("after_loss", [False, True], ids=["ordinary-inline", "after-eof"])
def test_owner_mail_does_not_bypass_a_short_retry_after_inside_the_primary_call(data_root, tmp_path, monkeypatch, after_loss):
    """The short delay survives rebuilding the request, including in an eligible wait after a loss."""
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death] * after_loss + [lambda: _http_refusal(503, retry_after=20)]})
    written = []
    letter = "Add the result to the report."

    def during_sleep(now, seconds):
        if not written and len(sent_at) == 1 + after_loss:
            arrives_at = sent_at[-1] + 2
            if now + seconds < arrives_at:
                return None
            assert owner_mailbox.write_owner_message(tmp_path, letter, "t-1a", msg_id="short-wait-mail")
            written.append(True)
            return max(0.0, arrives_at - now)
        return None

    sent_at, _waits = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    text, usage, _, registry = _run(tmp_path, llm, direct=True)
    assert not registry._ctx._in_slot_waits, "the wait is over: what the reply starts next is work, not waiting"
    assert written == [True] and len(sent_at) == len(_ledger(data_root)) == 2 + after_loss
    assert sent_at[-1] - sent_at[-2] >= 20 and letter in json.dumps(llm.sent[-1][1])
    assert sum(row.get("failure_code") == "provider_outcome_unknown" for row in usage["llm_call_refs"]) == after_loss
    assert text == f"answer from {PRIMARY}" and not usage.get("reason_code")


def test_short_retry_after_expiring_during_the_call_handoff_keeps_the_lost_round(data_root, tmp_path, monkeypatch):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    busy = _http_refusal(503)
    busy.response.headers["retry-after-ms"] = "250"
    llm = _RouteLLM(data_root, **{PRIMARY: [_death, lambda: busy]})
    sent_at, _ = _redial_clock(monkeypatch, llm)
    call_round = loop_mod._call_round_model

    def deliver_call_with_latency(ctx):
        reply = call_round(ctx)
        if sent_at == [0, 4]:
            loop_transport.time.sleep(0.5)  # post-call processing consumed the server's short delay
        return reply

    monkeypatch.setattr(loop_mod, "_call_round_model", deliver_call_with_latency)
    text, usage, trace, _ = _run(tmp_path, llm)
    assert sent_at[:2] == [0, 4] and len(sent_at) == len(_ledger(data_root)) == 3 and sent_at[-1] >= 12
    assert [(row["model"], row["error_kind"]) for row in _events(tmp_path, "llm_api_error")] == [
        (PRIMARY, "provider_outcome_unknown"), (PRIMARY, "provider_transient")]
    assert text == f"answer from {PRIMARY}" and not usage.get("reason_code") and "forced_finalization" not in trace


def test_owner_mail_in_finalization_grace_cannot_buy_a_recap_during_retry_after(data_root, tmp_path, monkeypatch):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "120")
    llm = _RouteLLM(data_root, **{PRIMARY: [lambda: _http_refusal(503, retry_after=20)]})
    arrived = []

    def during_sleep(now, seconds):
        if not arrived and now <= 7 <= now + seconds:
            assert owner_mailbox.write_owner_message(tmp_path, "Keep the source notes.", "t-1a", msg_id="grace-mail")
            arrived.append(7)
            return 7 - now
        return None

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    deadline = _dispatch_deadline(monkeypatch, 5)  # t=125 overall; t=7 is inside the 120 s reserve
    monkeypatch.setattr(loop_mod, "utc_now", lambda: datetime.fromtimestamp(loop_transport.time.time(), timezone.utc))
    text, usage, trace, _ = _run(tmp_path, llm, deadline_at=deadline)

    assert arrived == [7] and sent_at == [0] and len(_ledger(data_root)) == 1
    assert text != f"answer from {PRIMARY}" and usage["execution_status"] in {"failed", "infra_failed"}
    assert "forced_finalization" in trace


def test_execution_deadline_closes_lost_answer_wait_and_preserves_saved_words(data_root, tmp_path, monkeypatch):
    from ouroboros import model_wait

    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    llm = _RouteLLM(data_root, **{PRIMARY: [_death]})
    saved = "Draft finding.\n\nSecond line."

    def during_sleep(now, seconds):
        if now < 2 <= now + seconds:
            return 2 - now  # wake when the real waiter observes the bound, before the 4 s redial
        return None

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    monkeypatch.setattr(model_wait, "monotonic_now", lambda _slot=None: loop_transport.time.monotonic())
    with model_wait.execution_deadline_scope(2):
        text, usage, trace, _ = _run(tmp_path, llm, timed_control=True,
                                      prior=[{"role": "assistant", "content": saved}])

    assert sent_at == [0] and len(_ledger(data_root)) == 1 and text == saved
    assert (usage["execution_status"], usage["reason_code"]) == ("failed", "finalization_grace")
    assert trace["forced_finalization"]["control_reason"] == "execution_deadline"
    rows = _events(tmp_path, "network_wait")
    assert rows[0]["phase"] == "entered" and rows[-1]["phase"] == "ended"
    notice = (usage.get("terminal_host_notice", "") + usage.get("terminal_provider_notice", "")).lower()
    assert "1 lost answer" in notice and "cost" in notice and "unknown" in notice


@pytest.mark.parametrize("signal", ["peer", "context_place", "owner", "reply", "waking_place", "hurry", "stop"],
                         ids=["peer-mail-keeps-delay", "context-only-place-keeps-delay", "owner-mail-sends-sooner",
                              "owner-reply-sends-sooner", "waking-place-sends-sooner", "hurry-up-sends-sooner",
                              "stop-during-delay"])
def test_lost_answer_backoff_only_yields_early_to_owner_words_or_stop(data_root, tmp_path, monkeypatch, signal):
    """Three lost answers owe a 16 s pause from t=12. What asks for the next request at t=14, my human's Hurry up and an
    event that wakes this work included, gets it then. Other mail waits for the pause and rides the request after it."""
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    # A received refusal ends the Reply scenario without buying another round to answer the open Reply.
    llm = _RouteLLM(data_root, **{PRIMARY: [_death] * 3 + ([lambda: _http_refusal(400)] if signal == "reply" else [])})
    letter = "Use the saved intermediate draft."
    mail_at, shown = [], []
    stop = signal == "stop"

    def during_sleep(now, seconds):
        if len(llm.sent) < 3 or len(mail_at) >= 1 + stop:
            return None
        at = sent_at[2] + 2 * (len(mail_at) + 1)
        if now + seconds < at:
            return None
        if signal == "reply":
            from ouroboros.owner_relay import owner_quote, write_relay
            from tests.test_owner_relay import _replies

            (row, address), = _replies(tmp_path, letter)
            _, fresh = write_relay(tmp_path, "t-1a", relay_id=f"work-reply:{address}", note="", chat_id=1,
                                   teller_task_id="", work_reply=True, canonical_root=tmp_path,
                                   quotes=[owner_quote(tmp_path, row, address=address)])
            assert fresh
            shown.append(letter)
        elif not mail_at:
            shown.append(_write_mail(tmp_path, "peer" if stop else signal, letter))
        else:
            assert owner_mailbox.write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, "t-1a",
                                                      msg_id="direct-stop", kind=owner_mailbox.KIND_FINALIZE_NOW)
        mail_at.append(at)
        return max(0.0, at - now)

    sent_at, _waits = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    text, usage, trace, registry = _run(tmp_path, llm, direct=True)
    assert sent_at == pytest.approx([0, 4, 12] + {"peer": [28], "context_place": [28], "stop": []}.get(signal, [14]))
    assert mail_at == ([14, 16] if stop else [14])
    rows = _ledger(data_root)
    assert len(rows) == len(sent_at) and [row["state"] for row in rows[:3]] == ["unresolved"] * 3
    if stop:
        _assert_direct_stop(text, usage, trace, registry, lost=3)
    else:
        assert len(shown) == 1 and shown[0] in json.dumps(llm.sent[-1][1])
        if signal == "reply":
            assert _api_errors(tmp_path)[-1] == (PRIMARY, "bad_request")
        else:
            assert text == f"answer from {PRIMARY}"


@pytest.mark.parametrize("refused", ["before-the-loss", "by-the-granted-request"])
def test_a_resumed_wait_probes_again_unless_its_granted_request_was_refused(tmp_path, monkeypatch, refused):
    """Money ends the round after its probe succeeded. A 503 older than the loss says nothing of it, so the exact Resume
    probes again before a paid request. A 503 of the granted request itself answered it: the next one is only paced."""
    from ouroboros import budget_pause, loop_llm_call
    from ouroboros.artifacts import read_actor_source_bytes
    from supervisor.events_budget import install_exact_budget_pause
    from tests._budget_pause_exact_helpers import _running_row
    from tests.test_budget_pause_lineage import _sup
    from tests.test_stream_timeout_repeat import Wire, chunk, ok_wire
    from tests.test_transport_legacy_resume import WORK, _isolated_queue, _run_parkable_wire, _wire

    stale, spare, lost = refused == "before-the-loss", "vendor/spare", Wire(chunk({"content": "uncommitted"}))
    steps = [_http_refusal(503, retry_after=120), lost] if stale else [lost, *(_http_refusal(503) for _ in range(3))]
    queue, workers = _isolated_queue(tmp_path, monkeypatch, fallback=spare)
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "3")  # the primary's own bounded repeats of a plain 503
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda attempt, _transient: 4.0 * 2 ** attempt)
    llm = _wire(tmp_path, monkeypatch, *steps, ok_wire("Recovered after the pause."))
    _redial_clock(monkeypatch, llm)
    clock, primary = loop_transport.time, llm.default_model()
    task = {"id": WORK, "type": "task", "chat_id": 0, "root_task_id": WORK, "_attempt": 1,
            "metadata": {"root_task_id": WORK, "deadline_at": _dispatch_deadline(monkeypatch, 300)}}
    _running_row(tmp_path, WORK)
    workers.RUNNING[WORK] = {"task": task, "worker_id": 0, "attempt": 1}
    probes, sends, stopped = [], [], []
    create, reserve = llm._endpoint.chat.completions.create, ua.reserve_attempt

    def probe(_llm, model, **_kw):
        probes.append((round(clock.monotonic(), 3), model, len(llm.sent)))
        return REACHED

    def physical_send(**kwargs):
        sends.append((round(clock.monotonic(), 3), kwargs["model"]))
        return create(**kwargs)

    def reserve_until_the_money_ends(request):
        if len(llm.sent) == len(steps):  # the next request gets no reservation, so no call of it is recorded
            stopped.append(request.model)
            raise ua.BudgetExceeded("fixture fault before the reservation", root_task_id=WORK)
        return reserve(request)

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probe)
    monkeypatch.setattr(llm._endpoint.chat.completions, "create", physical_send)
    monkeypatch.setattr(budget_pause, "_publish_hold", lambda _ctx, row: pytest.fail(f"exact park/Resume held: {row}"))
    with monkeypatch.context() as no_money:
        no_money.setattr(ua, "reserve_attempt", reserve_until_the_money_ends)
        with pytest.raises(budget_pause.BudgetPauseRequested) as caught:
            _run_parkable_wire(tmp_path, llm, clock, task)
    budget_pause.end_dispatch_fence(WORK)
    paused = caught.value.pause
    before, first_probe = list(sends), (120, primary, 2) if stale else (4, primary, 1)
    assert before == ([(0, primary), (0, spare)] if stale else [(at, primary) for at in (0, 4, 8, 16)])
    assert stopped == [primary if stale else spare] and probes == [first_probe]
    if stale:  # the loss stays owed its probe in the saved round
        saved = json.loads(read_actor_source_bytes(tmp_path, WORK, paused["source_ref"]))["usage"]["_round_wait"]
        assert saved["wait_cause"] == "provider_outcome_unknown"

    install_exact_budget_pause(_sup(tmp_path, queue, workers), WORK, budget_pause.exact_pause_marker(paused)["checkpoint"])
    clock.sleep(2)
    grant = queue.resume_budget_paused_task(WORK)
    assert grant["ok"], grant
    resumed, = workers.PENDING
    text, _usage, trace = _run_parkable_wire(tmp_path, llm, clock, resumed)
    (at, model), = sends[len(before):]
    assert model == primary and (at == 122 if stale else at >= 24)
    assert probes == [first_probe, *([(122, primary, 2)] if stale else [])]
    assert text == "Recovered after the pause." and "forced_finalization" not in trace


@pytest.mark.parametrize("change", ["work", "main"], ids=["work-model-choice", "follows-main"])
def test_a_moved_work_route_does_not_wait_out_the_old_loss_delay(data_root, tmp_path, monkeypatch, change):
    from ouroboros import owner_model
    from ouroboros.model_slots import _main_model
    from tests._budget_pause_exact_helpers import _install_queue

    new_model, work = "openai::other", "t-1a"
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="", OUROBOROS_MODEL=PRIMARY, USE_LOCAL_MAIN=False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death] * 3})
    monkeypatch.setattr(llm, "default_model", _main_model)
    if change == "work":
        _, _, workers = _install_queue(tmp_path, monkeypatch)
        task = {"id": work, "type": "task", "chat_id": 1, "root_task_id": work, "_attempt": 1}
        workers.RUNNING[work] = {"task": task, "attempt": 1}
    changed = []

    def during_sleep(now, seconds):
        if not changed and now <= 14 <= now + seconds:
            if change == "work":
                assert owner_model.request(work, {"action": "set", "request_id": "pick-new-model", "model": new_model})["applied"] == "next_step"
            else:
                saved_settings(monkeypatch, data_root, OUROBOROS_MODEL=new_model)
            changed.append(14)
            return 14 - now
        return None

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    notes = []
    text, _, _, _ = _run(tmp_path, llm, task_type="task", timed_control=True, notes=notes)

    assert changed == [14] and sent_at == [0, 4, 12, 14]
    assert [model for model, _ in llm.sent] == [PRIMARY] * 3 + [new_model]
    assert [row["state"] for row in _ledger(data_root)] == ["unresolved"] * 3 + ["settled"]
    assert text == f"answer from {new_model}" and any("3 lost answers" in note for note in notes)


@pytest.mark.parametrize("act", ["pick", "main"], ids=["owner-picks-it", "main-moves-to-it"])
def test_a_refused_spare_is_asked_again_only_when_the_owner_moves_the_work_to_it(data_root, tmp_path, monkeypatch, act):
    """The spare's 404 holds through the waits, its key unchanged; only the owner's own move to it asks once more."""
    from ouroboros import owner_model, route_health
    from ouroboros.model_slots import _main_model
    from tests._budget_pause_exact_helpers import _install_queue

    spare, work, revision = "fb/one", "t-1a", f"api:openrouter#{'1' * 32}"
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS=spare, OUROBOROS_MODEL=PRIMARY, USE_LOCAL_MAIN=False)
    probes, acted = [], []
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda _llm, model, **_kw: (
        probes.append((loop_transport.time.monotonic(), model)) or (REACHED if model == spare else {})))
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], spare: [lambda: _http_refusal(404)]})
    llm.connection_revisions[spare] = revision  # the same key throughout
    monkeypatch.setattr(llm, "default_model", _main_model)
    monkeypatch.setattr(route_health, "live_connection_revision_key", lambda model, **_kw: llm.connection_revisions.get(model, ""))
    if act == "pick":
        _, _, workers = _install_queue(tmp_path, monkeypatch)
        task = {"id": work, "type": "task", "chat_id": 1, "root_task_id": work, "_attempt": 1}
        workers.RUNNING[work] = {"task": task, "attempt": 1}

    def during_sleep(now, seconds):
        if acted or not now <= 30 <= now + seconds:
            return None
        if act == "pick":
            assert owner_model.request(work, {"action": "set", "request_id": "pick-spare", "model": spare})["applied"] == "next_step"
        else:
            saved_settings(monkeypatch, data_root, OUROBOROS_MODEL=spare)
        acted.append(30)
        return 30 - now

    sent_at, _ = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    text, _, _, _ = _run(tmp_path, llm, task_type="task", timed_control=True)
    assert acted == [30] and sent_at == pytest.approx([0, 4, 30])
    assert [model for model, _ in llm.sent] == [PRIMARY, spare, spare]
    assert probes == [(4, PRIMARY), (12, PRIMARY), (28, PRIMARY), (30, spare)]
    assert llm.sent_revisions == ["", revision, revision] and text == f"answer from {spare}"


def test_peer_mail_preserves_the_last_send_before_the_dispatch_deadline(data_root, tmp_path, monkeypatch):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death, _death]})
    mail = "The peer saved the draft before the deadline."

    def during_sleep(now, seconds):
        if now < 2 <= now + seconds:
            assert len(llm.sent) == 1
            assert owner_mailbox.write_task_message(tmp_path, mail, "t-1a", source_task_id="peer-1",
                                                    provenance="peer_task", msg_id="last-wait-letter")
            return 2 - now
        return None

    sent_at, waits = _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    text, usage, trace, _ = _run(tmp_path, llm, deadline_at=_dispatch_deadline(monkeypatch, 5))

    # Mail at t=2 interrupts the t=4 wait. There is only one second of dispatch
    # time after that last retry: another loss must not buy a third call or recap.
    assert waits[:2] == [4.0, 2.0] and sent_at == [0.0, 4.0]
    assert mail not in json.dumps(llm.sent[0][1]) and mail in json.dumps(llm.sent[1][1])
    rows = _ledger(data_root)
    assert len({row["attempt_id"] for row in rows}) == len(rows) == 2
    assert [row["state"] for row in rows] == ["unresolved", "unresolved"]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == rows[-1]["attempt_id"]
    assert text != f"answer from {PRIMARY}"


@pytest.mark.parametrize("case,window,expected", [
    pytest.param("last", 20, [0, 4, 12, 17], id="last-redial-uses-three-second-margin"),
    pytest.param("fits", 29, [0, 4, 12, 28], id="fitting-delay-is-not-shortened"),
    pytest.param("vendor", 20, [0, 4], id="vendor-delay-outlasts-window"),
])
def test_lost_answer_at_a_deadline_keeps_the_existing_last_redial(data_root, tmp_path, monkeypatch, case, window, expected):
    saved_settings(monkeypatch, data_root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    steps = {"last": [_death] * 4, "fits": [_death] * 3,
             "vendor": [_death, lambda: _http_refusal(503, retry_after=120)]}[case]
    llm = _RouteLLM(data_root, **{PRIMARY: steps})
    sent_at, _ = _redial_clock(monkeypatch, llm)
    text, usage, trace, _ = _run(tmp_path, llm, deadline_at=_dispatch_deadline(monkeypatch, window))
    assert sent_at == expected and len(_ledger(data_root)) == len(expected)
    if case == "fits":
        assert text == f"answer from {PRIMARY}" and not usage.get("reason_code")
    else:
        assert text != f"answer from {PRIMARY}"  # an accidental further redial or recap would buy this
        assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
        if case == "last":
            assert _events(tmp_path, "network_wait")[-1]["detail"] == "deadline_after_final_redial"


def test_walk_can_still_reach_an_unused_route_after_multiple_losses(data_root, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one,fb/two")
    _observe(monkeypatch, REACHED)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death, _death], "fb/one": [_death]})
    text, _, _, _ = _run(tmp_path, llm)
    assert text == "answer from fb/two"
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one", "fb/two"]


def test_non_unknown_candidate_failure_cannot_buy_a_forced_summary_after_unknown():
    from ouroboros.loop_llm_call import provider_no_call_source

    usage = {"_last_llm_error_kind": "bad_request",
             "_pending_transport_outcome": {"physical_attempt_id": "earlier-unknown"}}
    assert provider_no_call_source(usage, False)[0] == "provider_outcome_unknown_no_resend"
    usage.pop("_pending_transport_outcome")
    assert provider_no_call_source(usage, False)[0] == ""  # normal finalization remains available


def test_without_a_configured_route_a_direct_turn_waits_and_continues_inside_its_bound(data_root, tmp_path, monkeypatch):
    """The existing managed recovery, extended to a direct turn: upstream observation, then a
    NEW attempt with facts-only input; never a paid same-request repeat."""
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL_FALLBACKS="")  # a saved blank: no chain
    observed = []
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda *_a, **_kw: observed.append(1) or {"kind": "upstream_http", "status_code": 200})
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: False)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death]})
    notes = []
    text, usage, _trace, _registry = _run(tmp_path, llm, direct=True, notes=notes)

    assert text == f"answer from {PRIMARY}" and observed == [1]
    assert [model for model, _messages in llm.sent] == [PRIMARY, PRIMARY]
    assert len(_notices(llm.sent[-1][1])) == 1
    rows = _events(tmp_path, "network_wait")
    assert rows[0]["phase"] == "entered" and rows[-1]["detail"] == "new_attempt_after_unknown_outcome"
    assert usage["transport_recovery"]["old_outcome"] == "unknown"


def test_direct_stop_during_the_unknown_wait_sends_nothing_further(data_root, tmp_path, monkeypatch):
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL_FALLBACKS="")  # a saved blank: no chain
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: {})

    def stop_arrives(_seconds, _wake):
        owner_mailbox.write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, "t-1a",
                                          msg_id="direct-stop", kind=owner_mailbox.KIND_FINALIZE_NOW)
        return True

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", stop_arrives)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death]})
    _text, usage, _trace, _registry = _run(tmp_path, llm, direct=True)

    assert [model for model, _messages in llm.sent] == [PRIMARY]
    assert [(row["state"], row["revision"]) for row in _ledger(data_root)] == [("unresolved", 4)]
    assert _ledger(data_root)[0]["physical_failure"]
    assert usage["_last_llm_error_kind"] == "provider_outcome_unknown"


@pytest.mark.parametrize("left_by", ["the_primary", "a_configured_route"])
def test_an_unreadable_accepted_operation_is_never_regenerated(data_root, tmp_path, monkeypatch, left_by):
    """Disallowed counterpart: the same operation may still finish, so neither a configured
    route nor a continuation runs; the turn ends on the honest no-resend terminal. A configured
    route that leaves one inside the primary's open wait retires that wait: a later observation grants nothing."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    walked = left_by == "a_configured_route"
    facts = iter([{}, REACHED])  # the primary's own step misses; nothing may ask a second time
    probes, _sleeps = _observe(monkeypatch, {})
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda *_a, **kw: probes.append(kw) or (next(facts) if walked else pytest.fail("no continuation")))
    llm = _RouteLLM(data_root, **({PRIMARY: [_death], "fb/one": [_unreadable]} if walked else {PRIMARY: [_unreadable]}))
    _text, usage, trace, _registry = _run(tmp_path, llm, direct=True)

    assert [model for model, _messages in llm.sent] == [PRIMARY, "fb/one"][:1 + walked] and len(probes) == walked
    assert usage["_pending_transport_outcome"]["same_operation_recoverable"] is True
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert [row["phase"] for row in _events(tmp_path, "network_wait")] == ["entered", "waiting", "continued"][:3 * walked]


@pytest.mark.parametrize("failure", ["refuses", "loses_its_answer"])
def test_an_adopted_fallback_that_fails_retains_the_primary_as_a_route(data_root, tmp_path, monkeypatch, failure):
    """Nothing in Settings repeats Main, yet the primary binding is tried when the acting fallback fails.
    Another acting route keeps its order: its lost answer walks at once, primary first, with no wait step."""
    from tests.test_completion_selection import finish

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    probes, sleeps = _observe(monkeypatch, {})
    failed = _death if failure == "loses_its_answer" else (lambda: RuntimeError("HTTP 400 bad request"))
    tool_call = {"id": "call-1", "type": "function", "function": {"name": "chat_history", "arguments": "{}"}}
    replies = iter([({"role": "assistant", "content": "", "tool_calls": [tool_call]}, {"prompt_tokens": 1, "completion_tokens": 1})])
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], "fb/one": [None, failed]})
    original = llm.chat
    selections = []

    def chat(**kwargs):
        if kwargs["model"] == "fb/one" and llm.scripts["fb/one"] and llm.scripts["fb/one"][0] is None:
            llm.scripts["fb/one"].pop(0)
            llm.sent.append(("fb/one", [dict(row) for row in kwargs["messages"]]))
            return next(replies)
        message, usage = original(**kwargs)
        if kwargs["model"] == PRIMARY and len(llm.sent) > 4:
            # The returned primary answer met the real handover continuation.
            # Select it explicitly instead of repeating unselected prose forever.
            assert kwargs["messages"][-1]["role"] == "user"
            assert any("No completion selection was made" in str(row.get("content"))
                       for row in kwargs["messages"])
            selections.append(PRIMARY)
            assert len(selections) == 1
            return finish(f"answer from {PRIMARY}"), usage
        return message, usage

    llm.chat = chat
    text, _usage, _trace, registry = _run(tmp_path, llm)

    sent = [model for model, _messages in llm.sent]
    # r1: primary unknown -> fb/one answers with a tool call; r2: fb/one refuses -> the primary answers
    # (a later primary round may follow: the host-driven handover's own recovery nudge).
    assert sent[:4] == [PRIMARY, "fb/one", "fb/one", PRIMARY] and set(sent[4:]) <= {PRIMARY}
    assert selections == [PRIMARY] and len(sent) == 5
    assert text == f"answer from {PRIMARY}"
    assert len(probes) == len(sleeps) == 1, "only the primary's own lost answer took the entry step"
    facts = [row["content"] for row in llm.sent[2][1] if "[ROUTE FACTS]" in str(row.get("content"))]
    assert len(facts) == 1 and PRIMARY in facts[0] and 'No timer returns this task' in facts[0]
    assert 'switch_model(primary="return")' in facts[0] and 'switch_model(primary="wait")' in facts[0]
    assert registry._ctx.primary_route == {"model": PRIMARY, "use_local": False, "role": "main"}


# -- binding identity -----------------------------------------------------------------------------


def test_each_candidate_reads_its_own_predecessors_refusal_before_its_send(data_root, tmp_path, monkeypatch):
    """A refusal the host does not recognise goes to the route that continues, with the facts in that request
    before it is measured and sent: who refused and when, each party's own sentence and codes, what the host did.
    The second candidate reads the first candidate's failure, never the primary's again, and a failed candidate's
    row does not stay in the transcript it shared (the first spare is of the primary's family, so it reads the
    canonical transcript itself). The owner's row names who said the sentence."""
    spare = "primary/spare"
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{spare},fb/two")

    def refused(body):
        error = RuntimeError(f"Error code: 400 - {body!r}")
        error.status_code, error.body = 400, body
        return error

    raw = ('data: {"error":{"code":"invalid_parameter_error","param":null,"message":"Range of input length should be '
           '[1, 983616]","type":"invalid_request_error"},"id":"chatcmpl-x"}\n\n')
    alibaba = {"code": 400, "message": "Provider returned error", "metadata": {"provider_name": "Alibaba", "raw": raw}}
    llm, notes = _RouteLLM(data_root, **{
        PRIMARY: [lambda: refused(alibaba)],
        spare: [lambda: refused({"code": 400, "message": "Unsupported parameter: reasoning"})]}), []
    text, _usage, _trace, _registry = _run(tmp_path, llm, notes=notes)

    assert [model for model, _ in llm.sent] == [PRIMARY, spare, "fb/two"] and text == "answer from fb/two"
    rows = [[str(row["content"]) for row in sent if "[ATTEMPT FACTS]" in str(row.get("content"))] for _model, sent in llm.sent]
    assert rows[0] == [] and len(rows[1]) == len(rows[2]) == 1
    assert rows[1][0].startswith(f"[ATTEMPT FACTS] The attempt before this request, on {PRIMARY}, ended without a usable answer at ")
    assert (' with HTTP 400: the provider said "Provider returned error" (code 400); Alibaba said "Range of input length '
            'should be [1, 983616]" (code invalid_parameter_error, invalid_request_error). The host filed it as a rejected '
            f"request, established no size cause and changed nothing in the request for it. The host now asks {spare} with "
            "this view as it stands. Facts, not an instruction.") in rows[1][0]
    assert "chatcmpl" not in rows[1][0] and "Error code" not in rows[1][0]  # no id, no printed exception
    assert f"on {spare}, ended without" in rows[2][0] and 'the provider said "Unsupported parameter: reasoning"' in rows[2][0]
    assert "Alibaba" not in rows[2][0] and rows[2][0].endswith("The host now asks fb/two with this view as it stands. "
                                                               "Facts, not an instruction.")
    assert (f'⚡ Fallback: trying {spare} after a rejected request on {PRIMARY}. Alibaba said: "Range of input length '
            'should be [1, 983616]"') in notes


def test_route_candidates_compare_complete_bindings_not_model_strings(monkeypatch, tmp_path):
    main = "claudexor::codex=gpt-test"
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", main)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    tool_ctx = SimpleNamespace(primary_route={"model": main, "use_local": False, "role": "main"})
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-b"]}))
    assert _route_candidates(tool_ctx, main, False, "main", None) == [(main, "fallback:0", False, False)]
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": [""]}))
    assert _route_candidates(tool_ctx, main, False, "main", None) == []  # the same binding is no alternative
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL_FALLBACKS="")  # a saved blank: no chain
    assert _route_candidates(tool_ctx, main, False, "main", None) == []  # an empty chain stays empty
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=f"{main},other/model")  # a saved chain beats the env
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-b", ""]}))
    acting = _route_candidates(tool_ctx, main, False, "fallback:0", None)
    assert acting == [(main, "main", False, True), ("other/model", "fallback:1", False, False)]
    owner_choice = SimpleNamespace(overrides={"main": {"model_account_override": "account-b"}})
    assert _route_candidates(tool_ctx, main, False, "fallback:0", owner_choice) == [
        ("other/model", "fallback:1", False, False)]  # the owner's wait-card choice made them one binding


# -- 2A: the acting model decides whether to return ----------------------------------------------


def test_switch_model_returns_to_the_exact_primary_binding_or_declares_a_wait(tmp_path):
    ctx = SimpleNamespace(primary_route={"model": "consc/model", "use_local": False, "role": "consciousness"},
                          model_wait_context=None, active_model_override=None, active_use_local_override=None,
                          active_effort_override=None)
    assert "primary route consc/model" in _switch_model(ctx, primary="return")
    assert (ctx.active_model_override, ctx.active_use_local_override, ctx.active_role_override) == (
        "consc/model", False, "consciousness")
    assert ctx.route_wait_on_primary is False and ctx.active_effort_override is None  # effort intent untouched
    ctx.model_wait_context = SimpleNamespace(overrides={"consciousness": {"model": "owner/choice", "use_local": True}})
    assert "wait for it" in _switch_model(ctx, primary="wait")
    assert (ctx.active_model_override, ctx.active_use_local_override, ctx.route_wait_on_primary) == (
        "owner/choice", True, True)
    assert "TOOL_ARG_ERROR" in _switch_model(ctx, primary="wait", model="x") or "without model" in _switch_model(
        ctx, primary="wait", model="x")
    assert "primary must be" in _switch_model(ctx, primary="later")
    assert "no recorded primary" in _switch_model(SimpleNamespace(primary_route=None), primary="return")


def test_a_declared_wait_keeps_refusals_and_outages_on_the_primary():
    ctx = SimpleNamespace(task_id="t", exact_model_route=False, route_wait_on_primary=True)
    refusal = {"_last_llm_resource_refusal": "quota"}
    for kind, usage in (("subscription_window_exhausted", refusal), ("transport_unavailable", {}),
                        ("provider_outcome_unknown", {})):
        assert loop_transport.fallback_chain_allowed(ctx, kind, None, usage) is False
    assert loop_transport.fallback_chain_allowed(ctx, "bad_request", None, {}) is True  # ordinary recovery stays
    # Owner choice A (12.11): the wait holds after a content refusal too, which has nothing to wait for: no episode.
    assert loop_transport.fallback_chain_allowed(ctx, "content_filter", None, {}) is False
    assert "content_filter" not in loop_transport.PRIMARY_REFUSAL_KINDS
    assert loop_transport.primary_refusal_wait(ctx, "content_filter") is False
    ctx.route_wait_on_primary = False
    assert loop_transport.fallback_chain_allowed(ctx, "subscription_window_exhausted", None, refusal) is True
    assert loop_transport.fallback_chain_allowed(ctx, "content_filter", None, {}) is True  # the walk as before


class _RepliesLLM(_RouteLLM):
    """``_RouteLLM`` whose ``(message, usage)`` steps are replies as written; an empty one is a provider's refusal."""

    def chat(self, **kwargs):
        steps = self.scripts.get(kwargs["model"]) or []
        if steps and isinstance(steps[0], tuple):
            self.sent.append((kwargs["model"], [dict(row) for row in kwargs["messages"]]))
            return tuple(json.loads(json.dumps(steps.pop(0))))  # each reply its own copy
        return super().chat(**kwargs)


@pytest.mark.parametrize("status,after_loss", [(429, False), (503, False), (503, True)])
def test_declared_primary_wait_paces_received_refusals_without_buying_a_spare(data_root, tmp_path, monkeypatch,
                                                                         status, after_loss):
    from tests.test_completion_selection import finish

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "3")  # bounded burst before handoff to the chosen wait
    wait = {"role": "assistant", "content": "", "tool_calls": [{"id": "wait-1", "type": "function",
            "function": {"name": "switch_model", "arguments": '{"primary":"wait"}'}}]}
    tokens = {"prompt_tokens": 1, "completion_tokens": 1}
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: REACHED)
    failures = ([_death, lambda: _http_refusal(status, retry_after=20)] if after_loss else [lambda: _http_refusal(status)] * 3)
    llm = _RouteLLM(data_root, **{PRIMARY: [(wait, tokens), *failures, (finish("done"), tokens)]})
    sent_at, _waits = _redial_clock(monkeypatch, llm)
    notes = []
    text, usage, trace, _ = _run(tmp_path, llm, notes=notes)
    expected = len(failures) + 2
    assert [model for model, _ in llm.sent] == [PRIMARY] * expected and text == "done"
    assert sent_at[-1] > sent_at[-2]
    errors = _events(tmp_path, "llm_api_error")
    assert [row["status_code"] for row in errors if row["status_code"] is not None] == [status] * (1 if after_loss else 3)
    assert len(_ledger(data_root)) == expected and "forced_finalization" not in trace
    if after_loss:
        assert sent_at[-1] - sent_at[-2] >= 20 and any("1 lost answer" in line for line in notes)
    else:
        assert any("waiting as chosen" in line.lower() for line in notes) and not any("lost answer" in line for line in notes)
    assert not usage.get("terminal_provider_notice")


@pytest.mark.parametrize("declared", [True, False])
def test_a_declared_wait_ends_a_content_refused_round_and_without_one_the_spare_is_asked(
        data_root, tmp_path, monkeypatch, declared):
    """After the primary's content refusal a declared wait asks no configured route: the round ends through the
    forced final, its prompt naming the refusal (never an outage), with the refusal's one feed row. Without a
    declared wait the walk asks the spare as before and its answer continues the work."""
    from tests.test_completion_selection import finish

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    tool = {"name": "switch_model", "arguments": json.dumps({"primary": "wait"})} if declared else {
        "name": "chat_history", "arguments": "{}"}
    first = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": tool}]}
    refusal = ({"role": "assistant", "content": "", "refusal": "Blocked here."}, {"response_finish_reason": "content_filter"})
    tokens = {"prompt_tokens": 1, "completion_tokens": 1}
    tools = {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {
        "name": "chat_history", "arguments": "{}"}}]}
    llm, notes = _RepliesLLM(data_root, **{PRIMARY: [(first, tokens), refusal, (finish("summary"), tokens)],
                                           "fb/one": [(tools, tokens), (finish("answer from fb/one"), tokens)]}), []
    text, _usage, _trace, _registry = _run(tmp_path, llm, notes=notes)

    words = loop_transport._FAILURE_KIND_WORDS["content_filter"]
    told = [note for note in notes if note.startswith("⚠️ No usable reply")]
    if declared:
        # Under unified content-refusal rules, a declared wait after content_filter never sends a paid forced-final
        # resend of the refused transcript; the round ends on same_route_refusal_no_resend with the refusal notice.
        assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY]
        assert "Blocked here." in text and "outage" not in text.lower()
        assert told == [f'⚠️ No usable reply after {words} on {PRIMARY}. The provider said: "Blocked here."']
        assert not any("Fallback" in note or "trying" in note for note in notes)
    else:
        assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one", "fb/one"] and text == "answer from fb/one"
        assert told == [] and any(note.startswith("⚡ Fallback: trying fb/one") and "Blocked here." in note for note in notes)


def test_primary_return_rebinds_role_and_leaves_auto_unpinned(monkeypatch):
    from ouroboros.loop_routes import _apply_round_route_overrides

    calls = []
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan",
                        lambda plan, *_a, **kwargs: calls.append(kwargs) or (plan, "low"))
    ctx = SimpleNamespace(primary_route={"model": "consc/model", "use_local": False, "role": "consciousness"},
                          model_wait_context=None, active_model_override=None, active_use_local_override=None,
                          active_effort_override=None)
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "consc/model")  # the CURRENT slot: a return re-reads it
    _switch_model(ctx, primary="return")
    messages = [{"role": "user", "content": "go"}]
    route = _apply_round_route_overrides(ctx, SimpleNamespace(_ctx=ctx), messages, ("fb/one", False, "high"),
                                         "plan", "max", "max", [])
    assert route == ("consc/model", False, "high", "plan", "low")
    assert calls[-1]["model_role"] == "consciousness" and calls[-1]["model_route"] == {}
    assert ctx.active_role_override is None  # one-shot


def test_initial_route_records_a_role_slot_primary(tmp_path):
    ctx = SimpleNamespace(task_model_override="consc/model", task_use_local_override=False,
                          task_metadata={"model_role": "consciousness"}, context_fit_plan=None)
    model, _effort, local, *_rest = loop_mod._initial_round_route(ctx, SimpleNamespace(default_model=lambda: "main/model"), "high")
    assert (model, local) == ("consc/model", False)
    assert ctx.primary_route == {"model": "consc/model", "use_local": False, "role": "consciousness"}


def test_route_facts_name_both_bindings_and_the_dated_failure_with_return_affordances():
    ctx = SimpleNamespace(primary_route={"model": "claudexor::codex=gpt-test", "use_local": False, "role": "main"})
    text = route_facts_text(ctx, model="fb/one", use_local=False, role="fallback:0",
                            failed_model="claudexor::codex=gpt-test",
                            failure={"failure_code": "subscription_window_exhausted", "ts": "2026-09-30T12:00:00Z",
                                     "reset_at": "2026-09-30T18:00:00Z"}, waiter=None)
    assert text.startswith("[ROUTE FACTS]") and "(role main; account Auto)" in text and "(role fallback:0)" in text
    assert "subscription_window_exhausted at 2026-09-30T12:00:00Z" in text and "2026-09-30T18:00:00Z" in text
    # A primary observation may have just reported catalog or quota metadata: the facts no longer deny one.
    assert 'switch_model(primary="return")' in text and 'switch_model(primary="wait")' in text
    assert "Facts, not an instruction:" in text and "No catalog check" not in text
    assert "No timer returns this task" in text and "never proves that the primary generates" in text
    assert route_facts_text(SimpleNamespace(), model="m", use_local=False, role="r", failed_model="p",
                            failure={}, waiter=None) == ""


def test_route_facts_reach_only_the_acting_routes_own_next_round(monkeypatch):
    from ouroboros import loop_model_call

    tool_ctx = SimpleNamespace(_route_facts_pending="[ROUTE FACTS] facts")
    monkeypatch.setattr(loop_mod, "_dispatch_round_model", lambda *_a, **_kw: ({"content": "x"}, 0.0))
    monkeypatch.setattr(loop_model_call.routing_wait, "append_routing_receipts", lambda _ctx: False)
    monkeypatch.setattr(loop_model_call, "_project_wake_input", lambda *_a, **_kw: False)
    monkeypatch.setattr(loop_mod, "_measure_round_main_fit", lambda *_a, **_kw: None)

    def call(defer):
        messages = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "tool round"}]
        loop_model_call._call_round_model(SimpleNamespace(
            tools=SimpleNamespace(_ctx=tool_ctx), messages=messages, defer_resource_wait=defer,
            attempt_cap=None, accumulated_usage={}, active_context_mode="max",
            active_model="m", active_use_local=False, tool_schemas=[]))
        return messages

    assert call(True)[-1]["content"] == "tool round"  # a candidate's copy never takes the note
    assert call(None)[-1]["content"] == "[ROUTE FACTS] facts"
    assert tool_ctx._route_facts_pending == "" and call(None)[-1]["content"] == "tool round"  # exactly once


# -- Claudexor custody: engine-terminal unknown vs. an operation that could not be read ----------


def test_engine_terminal_unknown_is_eligible_and_a_lost_control_link_is_not(setup):
    from ouroboros import llm_claudexor as transport

    _root, gateway, client = setup
    gateway.results, gateway.dispatch = [result(outcome="unknown"), result()], ["unknown", "response_received"]
    with pytest.raises(transport.ClaudexorModelError) as terminal:
        client.chat([{"role": "user", "content": "hi"}], "claudexor::codex=exact-model")
    assert terminal.value.code == "model_outcome_unknown" and terminal.value.same_operation_recoverable is False
    assert gateway.uploads[0][0]["account"]["mode"] == "auto"
    assert terminal.value.route["credentialProfileId"] == ROUTE["credentialProfileId"]
    assert terminal.value.requested_profile == ""
    gateway.pending = gateway.read_error = True
    with pytest.raises(transport.ClaudexorModelError) as lost:
        client.chat([{"role": "user", "content": "hi"}], "claudexor::codex=exact-model", timeout=0.01)
    assert lost.value.code == "model_outcome_unknown" and lost.value.same_operation_recoverable is True


@pytest.mark.parametrize("managed", [True, False])
def test_a_refused_read_of_an_accepted_operation_keeps_its_custody(tmp_path, monkeypatch, managed):
    """A 404 is no proof of non-dispatch: ordinary direct and queued calls rejoin the same operation."""
    from ouroboros import llm_claudexor
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    inv = llm_claudexor._ModelInvocation({"usage_model": "claudexor::codex=test"}, {}, {"timeout": 1})
    inv.operation_id, inv.invocation_id, inv.task_id, inv.root = "same-op", "same-attempt", "t", tmp_path
    inv.create_attempted = True
    reads = []
    ctx = SimpleNamespace(task_id="t", is_direct_chat=not managed)
    from tests._native_model_testing import round_receiver
    now = [0.0]
    monkeypatch.setattr(llm_claudexor, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))

    class Gateway:
        def get_model_operation(self, operation, **_kwargs):
            reads.append(operation)
            if len(reads) <= 2:
                raise ClaudexorUnavailable("http_404", "operation not found", status_code=404)
            return {"id": operation, "state": "succeeded", "dispatch": {"state": "response_received", "route": ROUTE},
                    "response": {"state": "ready", "ref": {"sha256": "exact"}}}

        def get_model_result(self, operation, **_kwargs):
            return b'{"outcome":"completed","message":{"content":"same operation answer"}}'

        def create_model_operation(self, *_a, **_kw):
            pytest.fail("a second model operation")

        def close(self):
            pass

    gateway = inv.gateway = Gateway()
    monkeypatch.setattr(llm_claudexor, "read_owned_gateway", lambda *, timeout_sec=None: gateway)
    monkeypatch.setattr(inv, "retain", lambda _raw: None)
    with round_receiver(ctx, tmp_path):
        assert inv.receive()["message"]["content"] == "same operation answer"
    assert reads == ["same-op"] * 3


def test_a_readable_unknown_after_a_granted_continuation_ends_the_episode(tmp_path):
    """Allowed vs disallowed after a grant: a new eligible unknown keeps the same episode
    (same clock and backoff), while one whose accepted operation is still readable ends it,
    so no further generation can be granted over an operation that may still finish."""
    def granted():
        return loop_transport.TransportWaitEpisode(
            wait_cause="provider_outcome_unknown", started_monotonic=0.0, continuation_granted=True,
            outcome_custody={"physical_attempt_id": "old"}, wait_iterations=1, redials=1)

    kwargs = dict(msg_present=False, error_kind="provider_outcome_unknown", drive_logs=tmp_path, task_id="t",
                  model="m", emit_progress=lambda *_a, **_kw: None)
    eligible = SimpleNamespace(task_id="t", _accumulated_usage={
        "_pending_transport_outcome": {"physical_attempt_id": "new", "outcome": "unknown"}})
    episode = granted()
    assert loop_transport.reconcile_transport_wait(episode, eligible, **kwargs) is episode
    assert not episode.continuation_granted and episode.outcome_custody["physical_attempt_id"] == "new"
    readable = SimpleNamespace(task_id="t", _accumulated_usage={"_pending_transport_outcome": {
        "physical_attempt_id": "new", "outcome": "unknown", "same_operation_recoverable": True}})
    assert loop_transport.reconcile_transport_wait(granted(), readable, **kwargs) is None
    waiting = granted()  # the same holds before any grant: a configured route may leave such an operation
    waiting.continuation_granted = False
    assert loop_transport.reconcile_transport_wait(waiting, eligible, **kwargs) is waiting
    assert loop_transport.reconcile_transport_wait(waiting, readable, **kwargs) is None


@pytest.mark.parametrize("kind", ["provider_transient", "rate_limit"])
def test_chosen_primary_refusal_keeps_existing_episode_bounds_and_unknown_custody(tmp_path, kind):
    ctx = SimpleNamespace(task_id="t", route_wait_on_primary=True, is_direct_chat=True, _accumulated_usage={})
    assert not loop_transport.fallback_chain_allowed(ctx, kind, None, {})
    episode = loop_transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", started_monotonic=12,
        wait_iterations=3, redials=3, continuation_granted=True, outcome_custody={"physical_attempt_id": "old"})
    kwargs = dict(drive_logs=tmp_path, task_id="t", model="primary", emit_progress=lambda *_a, **_kw: None)
    resumed = loop_transport.reconcile_transport_wait(episode, ctx, msg_present=False, error_kind=kind, **kwargs)
    assert resumed is episode and episode.wait_cause == kind and not episode.continuation_granted
    assert (episode.started_monotonic, episode.wait_iterations, episode.redials) == (12, 3, 3)
    assert episode.outcome_custody == {"physical_attempt_id": "old"}
    assert loop_transport.reconcile_transport_wait(episode, ctx, msg_present=True, error_kind="", **kwargs) is None
    ctx.route_wait_on_primary = False
    assert loop_transport.fallback_chain_allowed(ctx, kind, None, {})
    assert loop_transport.reconcile_transport_wait(None, ctx, msg_present=False, error_kind=kind, **kwargs) is None
    ctx.route_wait_on_primary, ctx.current_task_type = True, "presence"
    assert not loop_transport.primary_refusal_wait(ctx, kind)
    ctx.current_task_type, ctx.exact_model_route = "task", True
    assert not loop_transport.primary_refusal_wait(ctx, kind)


# -- The capability no-salvage verdict belongs to the acting route ------------------------------


def _model_refusal(code):
    from ouroboros.llm_claudexor import ClaudexorModelError

    return ClaudexorModelError({"code": code, "message": "The provider refused this request.", "retryable": False,
                                "context": {"httpStatus": 400}})


@pytest.mark.parametrize("other", ["invalid_request", "unsupported_parameter"])
@pytest.mark.parametrize("primary_refused", [True, False], ids=["primary_cannot_serve", "fallback_cannot_serve"])
def test_the_salvage_decision_belongs_to_the_acting_route(data_root, tmp_path, monkeypatch, primary_refused, other):
    """A route that cannot serve its model gets no salvage summary; a failed configured fallback's
    refusal neither grants nor takes away the acting route's own salvage."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    capability = "model_capability_refused"
    llm = _RouteLLM(data_root, **{PRIMARY: [lambda: _model_refusal(capability if primary_refused else other)],
                                  "fb/one": [lambda: _model_refusal(other if primary_refused else capability)]})
    text, _usage, _trace, _registry = _run(tmp_path, llm, direct=True)
    salvage = not primary_refused and other == "invalid_request"  # a generic request rejection identifies no field
    assert [model for model, _messages in llm.sent] == [PRIMARY, "fb/one"] + ([PRIMARY] if salvage else [])
    if salvage:
        assert "answer from " + PRIMARY in text


# -- A send the host withheld (no key) speaks only for its own route ---------------------------


class _KeylessRoutes(_RouteLLM):
    """``keyless`` models refuse before any physical attempt, as the transport does for a route with no key."""

    def __init__(self, root, keyless, **scripts):
        super().__init__(root, **scripts)
        self.keyless, self.refused = set(keyless), []

    def chat(self, **kwargs):
        from ouroboros.credential_refusal import CredentialMissing

        if kwargs["model"] in self.keyless:
            self.refused.append(kwargs["model"])
            raise CredentialMissing(getattr(self, "providers", {}).get(kwargs["model"], "openrouter"), "", kwargs["model"])
        return super().chat(**kwargs)


def _api_errors(logs):
    rows = [json.loads(line) for line in (logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [(row["model"], row["error_kind"]) for row in rows if row.get("type") == "llm_api_error"]


NO_KEY = "This request could not get an API key for OpenRouter, so {} was not asked."


def test_a_fallback_without_its_key_never_ends_the_turn_in_place_of_the_primary(data_root, tmp_path, monkeypatch):
    """A never-chosen OpenRouter fallback on an install without its key (Carbon r1): its refusal is an unsent
    alternative (``loop_transport.fallback_trial_evidence``), so the turn ends on the primary's received refusal and
    names the alternative that was not sent, never "could not get an API key" as the turn's whole reason."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    llm = _KeylessRoutes(data_root, {"fb/one"}, **{PRIMARY: [lambda: _model_refusal("model_capability_refused")]})
    text, usage, _trace, _registry = _run(tmp_path, llm, direct=True)
    assert [model for model, _messages in llm.sent] == [PRIMARY] and llm.refused == ["fb/one"]
    assert _api_errors(tmp_path) == [(PRIMARY, "bad_request"), ("fb/one", "provider_policy_refusal")]
    assert usage["_last_llm_error_kind"] == "bad_request"
    assert text.split("\n") == ["⚠️ A model request ended with a rejected request. Any files written so far are preserved.",
                                f"Alternative fb/one was not sent: {NO_KEY.format('fb/one')} Check the connection in "
                                "Settings › Accounts and keys, or choose another model."]


class _ClaudeReserve(_RouteLLM):
    """The Claude Code route goes through the real client to the engine simulator: a confirmed upload and create."""

    def __init__(self, root, client, **scripts):
        super().__init__(root, **scripts)
        self.client = client

    def chat(self, **kwargs):
        if kwargs["model"] != CLAUDE:
            return super().chat(**kwargs)
        self.sent.append((CLAUDE, []))
        return self.client.chat(**kwargs)


def _priced(said):
    """Another route's answer with its price: beside the simulator no catalog may be asked for one."""
    return {"role": "assistant", "content": said}, {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.01}


@pytest.mark.parametrize("later", [[], ["fb/two"]], ids=["last_reserve", "then_another"])
def test_a_claude_code_reserve_the_engine_took_is_never_called_unsent(data_root, tmp_path, monkeypatch, claude, later):
    """The engine confirmed the operation and ended it before any start: the walk's rows and the final answer say so
    and name the owner's step. The walk itself is unchanged: the next route is asked and exhaustion ends the turn."""
    _root, gateway, client = claude
    _ends_unoffered(monkeypatch, gateway)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", ",".join([CLAUDE, *later]))
    llm = _ClaudeReserve(data_root, client, **{PRIMARY: [lambda: _model_refusal("model_capability_refused")],
                                               "fb/two": [lambda: _model_refusal("model_capability_refused")]})
    notes = []
    text, _usage, _trace, _registry = _run(tmp_path, llm, direct=True, notes=notes)
    assert [model for model, _messages in llm.sent] == [PRIMARY, CLAUDE, *later]
    assert len(gateway.uploads) == len(gateway.creates) == 1  # the engine holds the request
    assert _api_errors(tmp_path) == [(model, "bad_request") for model in (PRIMARY, CLAUDE, *later)]
    told = ("did not start generation. Claudexor accepted the request but does not offer Claude Code now, "
            "so the model did not start an answer.")
    row = "⚡ Fallback: trying fb/two after the request to " if later else "⚡ Fallback: the request to "
    assert any(note.startswith(row) and told in note for note in notes)
    assert told in text and "Settings › Accounts and keys › Claude Code" in text
    assert not [words for words in (text, *notes) if "not sent" in words]


def test_an_accepted_claude_code_request_of_the_acting_route_opens_the_walk_with_its_step():
    """The acting route's own row carries the proof (``explain_unoffered``): the next route's row repeats the step."""
    row = {"model": CLAUDE, "failure_code": "bad_request", "engine_accepted": True, "presend_guidance": "Step."}
    said = loop_transport.fallback_reason_text({"_last_llm_failure": row}, CLAUDE, entry=True)
    assert said == f" after the request on {CLAUDE} did not start generation. Step."


LOST_ROWS = {  # by whether generation had begun: the end of the next route's row, and of the walk's last row
    False: (f" after a connection reset on {CLAUDE}; the earlier attempt’s outcome and any unreported cost stay unknown.",
            ", has no known outcome after a connection reset; its outcome and any unreported cost stay unknown."),
    True: (f" after a connection reset on {CLAUDE}; generation had already begun there, and any unreported cost stays unknown.",
           ", ended without a usable reply after a connection reset; generation had already begun there, and any unreported "
           "cost stays unknown."),
}


@pytest.mark.parametrize("begun,held", [(False, []), (True, []), (False, ["fb/held1", "fb/held2"])],
                         ids=["no_known_outcome", "generation_begun", "past_a_route_on_hold"])
def test_the_next_routes_row_names_the_reason_claude_code_gave_once_and_only_to_the_owner(data_root, tmp_path, monkeypatch,
                                                                                         claude, begun, held):
    """The row says why the request got no answer and what stays unknown. A route passed over on
    hold says only that; the next attempt's own failure follows in its own row. The engine's codes stay in Logs, and the
    models that go on are told what they were."""
    _root, gateway, client = claude
    _ends(gateway, _lost(begun))
    _bounded_creates(monkeypatch, gateway, 1)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", ",".join([*held, "fb/one", "fb/two"]))
    monkeypatch.setattr("ouroboros.loop_model_call.walk_route_hold", lambda binding, recovery: (
        ("retry_after", "it asked to wait") if binding[0] in held else walk_route_hold(binding, recovery)))
    llm = _ClaudeReserve(data_root, client, **{"fb/one": [lambda: _model_refusal("model_capability_refused")],
                                               "fb/two": [_priced("Answered.")]})
    llm.default_model, notes = lambda: CLAUDE, []
    text, usage, _trace, _registry = _run(tmp_path, llm, direct=True, notes=notes)
    assert text == "Answered." and [model for model, _messages in llm.sent] == [CLAUDE, "fb/one", "fb/two"]
    skips = [f"⚡ Fallback: the request to {route} was not sent: it asked to wait." for route in held]
    assert [note for note in notes if "fb/held" in note or "connection reset" in note] == [
        *skips, "⚡ Fallback: trying fb/one" + LOST_ROWS[begun][0]]
    assert "⚡ Fallback: trying fb/two after a rejected request on fb/one." in notes
    assert _api_errors(tmp_path)[0] == (CLAUDE, "provider_error" if begun else "provider_outcome_unknown")
    assert usage["llm_call_refs"][0]["unanswered_display_kind"] == "connection_reset"
    codes = ("ECONNRESET", "connection_failed", "connection_reset")
    assert not [said for said in codes if said in str(notes)] and not [said for said in (*codes, "connection reset") if said in str(llm.sent)]


@pytest.mark.parametrize("begun", [False, True], ids=["no_known_outcome", "generation_begun"])
def test_only_the_last_visible_hold_reports_the_lost_claude_request(data_root, tmp_path, monkeypatch, begun):
    """A later walk in the same round can pass over a route whose hold was already shown."""
    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    tools._ctx.task_id = "t-1a"
    llm = _RouteLLM(data_root)
    kind = "provider_error" if begun else "provider_outcome_unknown"
    usage = {"_last_llm_error_kind": kind, "_last_llm_failure": {
        "model": CLAUDE, "failure_code": kind, "unanswered_display_kind": "connection_reset"}}
    monkeypatch.setattr("ouroboros.failure_classification.RecoveryRoutes.holds", lambda self, binding: (30, {}))

    def walk(routes):
        notes = []
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", routes)
        loop_mod._run_cross_model_fallback_chain(
            llm=llm, ctx=tools._ctx, tools=tools, messages=[], active_model=CLAUDE, active_use_local=False,
            tool_schemas=[], active_effort="high", max_retries=1, drive_logs=tmp_path, task_id="t-1a",
            round_idx=1, event_queue=None, accumulated_usage=usage, task_type="task", emit_progress=notes.append,
            context_fit_plan=None, active_context_mode="max")
        return notes

    row = "⚡ Fallback: the request to fb/{} was not sent: the provider asked to wait another 30s."
    cause = " That came" + LOST_ROWS[begun][0]
    assert walk("fb/three") == [row.format("three") + cause]
    assert walk("fb/one,fb/two,fb/three") == [row.format("one"), row.format("two") + cause]
    assert walk("fb/one,fb/two,fb/three") == []
    assert not llm.sent


@pytest.mark.parametrize("begun", [False, True], ids=["no_known_outcome", "generation_begun"])
def test_a_walk_that_ends_on_a_lost_claude_code_request_names_its_reason(data_root, tmp_path, monkeypatch, claude, begun):
    _root, gateway, client = claude
    _ends(gateway, _lost(begun))
    _bounded_creates(monkeypatch, gateway, 1)
    _observe(monkeypatch, REACHED)  # after an unknown outcome the primary answers its next attempt
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", CLAUDE)
    llm, notes = _ClaudeReserve(data_root, client, **{PRIMARY: [lambda: _model_refusal("model_capability_refused"),
                                                                _priced("Answered.")]}), []
    _run(tmp_path, llm, direct=True, notes=notes)
    assert [note for note in notes if "connection reset" in note] == [f"⚡ Fallback: the last attempt, on {CLAUDE}" + LOST_ROWS[begun][1]]


def test_a_reason_is_told_only_of_the_attempt_that_left_it():
    """A call that sent nothing leaves the row it found, also under the same model's name (``fresh``)."""
    usage = {"_last_llm_failure": {"model": CLAUDE, "failure_code": "provider_outcome_unknown",
                                   "unanswered_display_kind": "connection_reset"}}

    def told(model, fresh):
        return [words for words in (loop_transport.fallback_reason_text(usage, model, fresh=fresh),
                                    loop_transport.fallback_last_attempt_words(usage, model, fresh=fresh),
                                    untold_reason(usage, model, False, fresh)) if "a connection reset" in words]

    assert len(told(CLAUDE, True)) == 3 and told(CLAUDE, False) == told("fb/one", True) == []


@pytest.mark.parametrize("fallbacks", ["", "fb/one"], ids=["alone", "after_a_failed_fallback"])
def test_a_primary_without_its_key_takes_no_second_send(data_root, tmp_path, monkeypatch, fallbacks):
    """The primary had no key: the salvage summary was one more send on that same route, refused again (Carbon r1).
    Its refusal is said once; alone it is the turn's reason, after a fallback that was asked the received refusal is."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fallbacks)
    llm = _KeylessRoutes(data_root, {PRIMARY}, **{"fb/one": [lambda: _model_refusal("invalid_request")]})
    notes = []
    text, usage, _trace, _registry = _run(tmp_path, llm, direct=True, notes=notes)
    assert llm.refused == [PRIMARY] and [model for model, _messages in llm.sent] == (["fb/one"] if fallbacks else [])
    assert _api_errors(tmp_path) == [(PRIMARY, "provider_policy_refusal")] + ([("fb/one", "bad_request")] if fallbacks else [])
    assert any(NO_KEY.format(PRIMARY) in note for note in notes)  # the owner reads why the primary was not asked
    if fallbacks:
        assert text.startswith("⚠️ The model provider returned no usable response.") and "rejected as invalid" in text
    else:
        assert text.startswith("⚠️ " + NO_KEY.format(PRIMARY)) and usage["_last_llm_route_withheld"].startswith(NO_KEY.format(PRIMARY))


# -- The primary's refusal stays the turn's reason past a fallback that was never asked (Carbon r3, C10) ---------------

TERRA = "openai/gpt-6.1-terra"  # the shipped fallback proposed for an install without an OpenRouter key
RESET = "2026-11-29T12:00:00Z"


def _engine_refusal(code, **context):
    """The Claudexor engine's terminal not-started receipt, raised by its transport before any generation."""
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    return ClaudexorModelNotDispatched({"code": code, "message": "The engine refused before dispatch.", "retryable": False,
                                        "context": {"generationStarted": False, **context}}, model_role="main")


def _stopped_local_server():
    """A stopped local server: the OpenAI SDK's connection error over the socket's refused connect."""
    return httpx.ConnectError("[Errno 61] Connection refused")


PRIMARY_REFUSALS = {
    "engine_capability_refused": ("claudexor", lambda: _engine_refusal("model_capability_refused")),
    "stopped_local_server": ("local", _stopped_local_server),
}


def _turn(data_root, tmp_path, monkeypatch, refusal, fallbacks, *, wait_task=None, task_type=""):
    """One turn whose primary keeps refusing (``refusal``: its provider and failure), on ``fallbacks``."""
    from ouroboros import loop_llm_call, model_wait, owner_pause

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fallbacks)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)  # its repeats, at once
    provider, step = refusal
    llm = _KeylessRoutes(data_root, {TERRA}, **{PRIMARY: [step] * 40})
    llm.providers = {PRIMARY: provider}
    notes = []
    if wait_task is None:
        return (*_run(tmp_path, llm, direct=True, notes=notes, task_type=task_type), llm, notes)
    monkeypatch.setattr(owner_pause, "wait_member_fence", lambda _ctx: {})  # no Pause, Stop or deadline holds it
    monkeypatch.setattr(owner_pause, "member_fence", lambda *_a, **_kw: {})
    monkeypatch.setattr(model_wait.TaskModelWait, "control_reason", lambda _self, **_kw: None)
    with model_wait.task_model_wait_scope(task=wait_task, drive_root=data_root, event_queue=None, worker_slot_held=False,
                                          owner_control=lambda: None):
        return (*_run(tmp_path, llm, direct=True, notes=notes, task_type=task_type), llm, notes)


@pytest.mark.parametrize("refusal", list(PRIMARY_REFUSALS))
def test_a_primary_refused_before_dispatch_stays_the_reason_past_a_keyless_fallback(data_root, tmp_path, monkeypatch,
                                                                                    refusal):
    """A primary refused before any request left (the engine's ``model_capability_refused`` receipt, a stopped local
    server's refused connect), then the shipped OpenRouter fallback on an install without that key: the turn ends on
    the primary's own refusal, as it would with no fallback at all, and the fallback is only an alternative not sent.
    The turn named the missing OpenRouter key instead (Carbon r3)."""
    alone = _turn(data_root, tmp_path / "alone", monkeypatch, PRIMARY_REFUSALS[refusal], "")
    text, usage, _trace, _registry, llm, _notes = _turn(data_root, tmp_path / "walked", monkeypatch,
                                                         PRIMARY_REFUSALS[refusal], TERRA)
    assert llm.refused == [TERRA] and TERRA not in [model for model, _messages in llm.sent], (text, _notes)
    assert text.split("\n")[0] == alone[0].split("\n")[0] and "API key for OpenRouter" not in text.split("\n")[0]
    assert usage["_last_llm_error_kind"] == alone[1]["_last_llm_error_kind"] != "provider_policy_refusal"
    assert [line for line in text.split("\n") if TERRA in line] in ([], [
        f"Alternative {TERRA} was not sent: {NO_KEY.format(TERRA)} Check the connection in Settings › Accounts and keys, "
        "or choose another model."])


@pytest.mark.parametrize("turn", ["presence", "restricted_return"])
def test_a_deferred_primary_refusal_stays_the_reason_past_a_keyless_fallback(data_root, tmp_path, monkeypatch, turn):
    """A turn that may not wait for the owner (a Presence turn, a program's restricted return) defers the primary's
    spent subscription window to the configured routes. The shipped fallback without its OpenRouter key was not asked:
    the turn ends on the spent window and its reset, never on that key (Carbon r3: the key's words ended the turn, and
    the window's kind and reset time were overwritten)."""
    task = ({"id": "t-1a", "_attempt": 1, "_presence_turn": True} if turn == "presence" else
            {"id": "t-1a", "_attempt": 1, "admission_author": {"late_report_ref": "report-1"}})
    refusal = ("claudexor", lambda: _engine_refusal("subscription_window_exhausted", resetsAt=RESET))
    text, usage, _trace, _registry, llm, _notes = _turn(data_root, tmp_path, monkeypatch, refusal, TERRA, wait_task=task,
                                                        task_type="presence" if turn == "presence" else "")
    assert llm.refused == [TERRA] and TERRA not in [model for model, _messages in llm.sent], (text, _notes)
    assert (usage["_last_llm_error_kind"], usage.get("_last_llm_reset_at")) == ("subscription_window_exhausted", RESET)
    first = text.split("\n")[0]
    assert "API key for OpenRouter" not in first and RESET in text
    assert f"tried without an answer: {TERRA}" not in text


def test_unreleased_engine_receipt_keeps_the_id_and_stops_the_walk(data_root, tmp_path, monkeypatch, claude):
    from ouroboros.transport_custody import engine_hold

    _, gateway, client = claude
    _ends_unoffered(monkeypatch, gateway)
    release = ua.release_pre_dispatch_attempt

    def busy(reservation, *args, **kwargs):
        return False if reservation.provider == "claudexor" else release(reservation, *args, **kwargs)

    monkeypatch.setattr(ua, "release_pre_dispatch_attempt", busy)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{CLAUDE},fb/two")
    llm = _ClaudeReserve(data_root, client, **{PRIMARY: [lambda: _model_refusal("model_capability_refused")],
                                               "fb/two": [lambda: _model_refusal("model_capability_refused")]})
    text, usage, *_ = _run(tmp_path, llm, direct=True)
    assert [model for model, _ in llm.sent] == [PRIMARY, CLAUDE]
    row = engine_hold(usage, 1)
    assert row["operation_id"] == "op-0" and row["engine_accepted"] and row["provider_not_dispatched"]
    assert row["attempt_custody_state"] == "unresolved" and row["physical_attempt_id"] == gateway.creates[0]
    assert "accepted the request" in row["presend_guidance"] and "not sent" not in text
