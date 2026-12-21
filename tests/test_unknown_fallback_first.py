"""Owner decisions 1A/2A (#1407/#1409), 1A as amended on 2026-11-11: an acting primary's lost
answer gets its own observed continuation first, then the configured routes and the wait; one
recovery for direct and queued turns, typed unknown eligibility, and model-owned return to the primary.

Real round loop, round dispatcher and physical-attempt ledger; only each model's socket is
scripted, so the ledger proves which physical attempts existed and under which identity.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

import ouroboros.loop as loop_mod
import ouroboros.loop_transport as loop_transport
from ouroboros import owner_mailbox
from ouroboros import usage_accounting as ua
from ouroboros.loop import run_llm_loop
from ouroboros.loop_model_call import _route_candidates
from ouroboros.primary_route_observation import route_facts_text
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.tools.control_runtime import _switch_model
from ouroboros.tools.registry import ToolRegistry
from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
from tests.test_llm_claudexor import ROUTE, result
from tests.test_llm_claudexor import setup as gateway_fixture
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

    def default_model(self):
        return PRIMARY

    def chat(self, **kwargs):
        model = kwargs["model"]
        self.sent.append((model, [dict(row) for row in kwargs["messages"]]))
        steps = self.scripts.get(model) or []
        step = steps.pop(0) if steps else None

        def send():
            if step is not None:
                error = step()
                if isinstance(error, httpx.HTTPError):
                    raise RuntimeError("Connection error.") from error
                raise error
            return {"content": "ok"}

        request = ua.AttemptRequest(model=model, provider=getattr(self, "providers", {}).get(model, "openrouter"),
                                    reservation_usd=1.0, drive_root=self.root,
                                    task_id="t-1a", root_task_id="t-1a", source="test.unknown_fallback_first")
        ua.execute_physical_attempt(request, send, extractor=lambda _resp: ({"prompt_tokens": 1, "completion_tokens": 1}, 0.01, True))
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


def _run(tmp_path, llm, *, direct=False, notes=None, event_queue=None, task_type=""):
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.is_direct_chat = direct
    notes = [] if notes is None else notes
    with ua.usage_scope(ua.UsageScope(drive_root=llm.root, task_id="t-1a", root_task_id="t-1a", global_limit_usd=100)):
        text, usage, trace = run_llm_loop(
            messages=[{"role": "user", "content": "go"}], tools=registry, llm=llm, drive_logs=tmp_path,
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
            "fails_otherwise": [grant],
            "is_not_observed": [("continued", "upstream_not_observed"), spare_answered]}[then]]
    # Only an observed upstream is announced as restored: the spare's answer says nothing about the primary.
    assert sum("Connection restored" in note for note in notes) == (then != "is_not_observed")
    assert not any("connection restored after" in note for note in notes)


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
                        lambda *_a, **kw: probes.append(kw) or next(facts))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep",
                        lambda seconds, _wake: sleeps.append(seconds) or False)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], "fb/one": [_death]})
    text, usage, _trace, _ctx = _run(tmp_path, llm, direct=True)
    answered = PRIMARY if second_observation == "reached" else "fb/one"
    assert text == f"answer from {answered}"
    assert [model for model, _ in llm.sent] == [PRIMARY, "fb/one", answered]
    assert len(probes) == len(sleeps) == 2  # the primary's own step, then the same episode paces recovery
    assert [probe["expected_route"] for probe in probes] == [{}, {}]  # the primary's own lost attempt, never the fallback's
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


def _http_refusal(status):
    error = RuntimeError("provider refusal")
    error.status_code = status
    return error


@pytest.mark.parametrize("fallback_error", [_death, lambda: _http_refusal(400)],
                         ids=["lost_candidate", "refused_candidate"])
def test_missed_probes_cannot_reopen_the_fallback_walk_forever(data_root, tmp_path, monkeypatch, fallback_error):
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    probes, sleeps = _observe(monkeypatch, {})
    llm = _RouteLLM(data_root, **{PRIMARY: [_death], "fb/one": [fallback_error] * 4})
    _text, usage, trace, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY, "fb/one", "fb/one"]
    assert len(probes) == len(sleeps) == 2
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert usage["terminal_provider_cause"] == "provider_outcome_unknown"


def test_unsent_redials_with_sent_fallbacks_keep_the_original_unknown(data_root, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    _observe(monkeypatch, REACHED)

    def unsent():
        return httpx.ConnectError("connection refused")

    llm = _RouteLLM(data_root, **{PRIMARY: [_death, unsent, unsent],
                                  "fb/one": [lambda: _http_refusal(400)] * 2})
    _text, usage, trace, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one", PRIMARY, "fb/one"]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == _ledger(data_root)[0]["attempt_id"]


def test_new_transport_episode_does_not_forget_a_lost_answer(data_root, tmp_path, monkeypatch):
    """The primary refusal closes the original episode. Only the fallback's last call was unsent."""
    from ouroboros import loop_llm_call

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *a, **kw: True)
    _observe(monkeypatch, REACHED)

    llm = _RouteLLM(data_root, **{PRIMARY: [_death, lambda: _http_refusal(400)],
                                  "fb/one": [lambda: _http_refusal(503), lambda: httpx.ConnectError("connection refused")]})
    _text, usage, trace, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one", "fb/one"]
    assert [row.get("failure_code") for row in usage["llm_call_refs"]] == [
        "provider_outcome_unknown", "bad_request", "provider_transient", "transport_unavailable"]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == _ledger(data_root)[0]["attempt_id"]


def test_retry_after_does_not_renew_a_spent_lost_answer_walk(data_root, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    _observe(monkeypatch, REACHED)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_: True)  # wake even a long wait
    busy = _http_refusal(503)
    busy.retry_after_sec = 120
    llm = _RouteLLM(data_root, **{PRIMARY: [_death, lambda: busy], "fb/one": [lambda: _http_refusal(400)]})
    _text, usage, trace, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY, "fb/one"]
    assert usage["_acting_route_failure"]["retry_after_sec"] == 120
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert _events(tmp_path, "network_wait")[-1]["detail"] == "unknown_recovery_exhausted"


def test_retry_after_without_a_loss_still_waits_then_answers(data_root, tmp_path, monkeypatch):
    import time
    from ouroboros import failure_classification

    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL_FALLBACKS="")
    elapsed = []
    now = time.time()
    clock = SimpleNamespace(monotonic=lambda: sum(elapsed), time=lambda: now + sum(elapsed))
    monkeypatch.setattr(loop_transport, "time", clock)
    monkeypatch.setattr(failure_classification, "time", clock)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda sec, wake: elapsed.append(sec) or False)
    busy = _http_refusal(503)
    busy.retry_after_sec = 120
    llm = _RouteLLM(data_root, **{PRIMARY: [lambda: busy]})
    text, usage, _, _ = _run(tmp_path, llm)
    assert [model for model, _ in llm.sent] == [PRIMARY, PRIMARY] and sum(elapsed) == pytest.approx(120)
    assert text == f"answer from {PRIMARY}" and "transport_recovery" not in usage


def test_last_walk_can_still_reach_an_unused_route(data_root, tmp_path, monkeypatch):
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
    assert all("Stop cancels" not in note for note in notes)  # an interactive episode's wording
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
        assert [model for model, _ in llm.sent] == [PRIMARY] * 3 and text == "summary"
        prompt = str(llm.sent[-1][1][-1].get("content"))
        assert f"This round's failed asks: {words} on {PRIMARY} once." in prompt and "outage" not in prompt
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
    monkeypatch.setattr(llm_claudexor, "current_model_wait",
                        lambda: SimpleNamespace(tool_context=ctx, control_reason=lambda: None))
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
    monkeypatch.setattr(llm_claudexor, "read_owned_gateway", lambda: gateway)
    monkeypatch.setattr(inv, "retain", lambda _raw: None)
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
