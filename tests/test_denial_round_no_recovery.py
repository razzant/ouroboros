"""A round that met a typed Codex denial walks the configured routes, but it never starts, restores or
resumes an automatic transport wait, probe or post-wait redial. An attempt whose outcome stays unknown ends the round
on ``provider_outcome_unknown_no_resend``; a quota card still opens for a model that did not decline. The real round
loop runs over the scripted engine of ``tests/_native_model_testing``."""
from datetime import datetime, timedelta, timezone
import json
import time
from types import SimpleNamespace

import pytest

from ouroboros import loop_routes, loop_transport, route_choice
from ouroboros.failure_classification import RecoveryRoutes
from ouroboros.loop_routes import UNSENT_DECLINE_KEY, declined_send
from ouroboros.primary_route_observation import recorded_denial
from tests._native_model_testing import A, live_wait as live_wait, setup as setup  # noqa: F401 -- the shared scripted engine and its fixtures
from tests._native_model_testing import B, C, MODEL, SIBLING, THIRD, _BAD, _DENIED, _FILTERED, _LOST, _QUOTA, _WORDS, _refusal_rows, _says, _scripted_round, main_call as main_call, result  # noqa: F401 -- the shared scripted engine and its fixtures

UNKNOWN = "provider_outcome_unknown_no_resend"


@pytest.fixture(autouse=True)
def fixed_redial_clock(monkeypatch):
    # The scripted waiter observes the full sleep without advancing wall time.
    monkeypatch.setattr(loop_transport, "time", SimpleNamespace(monotonic=lambda: 1000.0, time=time.time))


def _network_waits(main_call):
    log = main_call[0].drive_logs / "events.jsonl"
    return [(row.get("phase"), row.get("detail")) for row in map(json.loads, log.read_text().splitlines()) if "network_wait" in row.get("type", "")]


def test_a_lost_reply_after_the_denial_ends_the_round_without_a_wait(main_call, monkeypatch):
    """The primary declines and the spare loses its reply. No wait opens, nothing is sent twice, and the run ends
    on the lost attempt, which stays the reported outcome."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_DENIED, _says("never")], B: [_LOST] * 8 + [_says("spare")]})
    assert run.models == [A, B] and run.waits == [] and run.text != "never", (run.models, run.waits)
    assert run.source == UNKNOWN and run.text != "spare"
    assert run.usage.get("_pending_transport_outcome") and run.usage.get("execution_status") == "infra_failed"
    assert run.usage.get("reason_code") == "provider_unavailable"


def test_a_recovered_network_does_not_redial_the_spare_that_lost_its_reply(main_call, monkeypatch):
    """The spare loses its reply while the probes report the network back. It is sent exactly once: no probe, no
    redial and no wait follow the denial."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_DENIED, _says("never")], B: [_LOST, _says("spare")]})
    assert run.models == [A, B] and run.waits == [] and run.text != "spare" and run.source == UNKNOWN


def test_a_lost_reply_before_the_denial_opens_no_quota_card_for_a_model_that_did_not_decline(main_call, monkeypatch):
    """The primary loses a reply on account b and declines on account c, the spare reports quota. The round's unknown
    attempt ends it at the denial: no card opens for the spare and nothing is sent to it, on no role and no account; the
    primary is not asked on another account after its denial."""
    polls = []
    real = route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        polls.append(1)
        if len(polls) == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")  # the spare left Settings while its card was open
        return real(waiter, *args, **kwargs)

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(main_call, monkeypatch, [MODEL, SIBLING],
                         {A: [_LOST, _LOST, _DENIED, _says("never")], B: [_QUOTA, _says("spare")]}, accounts=("account-b", "account-c"))
    assert not polls and run.cards == 0 and B not in run.models and run.text != "spare", (run.sent, run.notes)
    assert [model for model, _account in run.sent[:3]] == [A, A, A] and run.sent[2][1] != "account-a"
    assert run.models == [A, A, A] and run.waits == [4.0], (run.models, run.waits)  # the one wait came before the denial
    assert run.source == UNKNOWN


@pytest.mark.parametrize("first", [_BAD, _FILTERED], ids=["400", "content-filter"])
def test_a_lost_reply_after_a_later_denial_sends_exactly_each_route_once(main_call, monkeypatch, first):
    """The primary refuses, the first spare declines and the second loses its reply. Exactly A, B
    and C are sent; the run ends on the lost attempt."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [first, _says("never")], B: [_DENIED], C: [_LOST] * 8 + [_says("third")]})
    assert run.models == [A, B, C] and run.waits == [] and run.text not in ("never", "third"), (run.models, run.waits)
    assert run.source == UNKNOWN and run.usage.get("_pending_transport_outcome")


def test_an_unknown_before_the_denial_is_never_followed_by_another_send(main_call, monkeypatch):
    """The primary loses two replies and another account of it declines. The round's unknown attempt ends it at the
    denial: no wait is restored, the spare is not sent and the run ends on the primary's unknown attempt."""
    run = _scripted_round(main_call, monkeypatch, [MODEL, SIBLING],
                         {A: [_LOST, _LOST, _DENIED, _says("never")], B: [_BAD, _says("resent")]}, accounts=("account-b", "account-c"))
    assert [model for model, _account in run.sent] == [A, A, A] and run.models.count(B) == 0 and run.text != "resent"
    assert run.waits == [4.0] and run.source == UNKNOWN, (run.sent, run.waits, run.source)  # only the wait before the denial
    assert ("ended", "denial_round") in _network_waits(main_call)
    unknown = [row for row in run.usage["llm_call_refs"] if row.get("failure_code") == "provider_outcome_unknown"]
    assert len(unknown) == 2 and run.usage["_pending_transport_outcome"].get("physical_attempt_id") == unknown[-1]["physical_attempt_id"]


@pytest.mark.parametrize("remaining_binding", [False, True], ids=["denial-after-paced-redial", "denial-in-current-walk"])
def test_a_spare_that_lost_its_reply_is_never_sent_again(main_call, monkeypatch, remaining_binding):
    """The primary can decline after another paced redial or within the walk.
    Either denial fences further recovery and preserves the spare's lost attempt."""
    routes = [SIBLING, MODEL] if remaining_binding else [SIBLING]
    run = _scripted_round(main_call, monkeypatch, routes, {A: [_LOST, _LOST, _DENIED], B: [_LOST, _says("resent")]})
    assert run.models == [A, A, B, A] and run.text != "resent" and run.cards == 0
    assert len(run.waits) == (1 if remaining_binding else 2)
    pending = run.usage["_pending_transport_outcome"]
    assert run.source == UNKNOWN and pending.get("model") == SIBLING and pending.get("operation_id") == "op-2", (run.source, pending)
    lost = [row for row in run.usage["llm_call_refs"] if row.get("failure_code") == "provider_outcome_unknown"]
    assert pending["physical_attempt_id"] == lost[-1]["physical_attempt_id"]
    assert loop_routes.unknown_after_denial(run.usage, 1).get("physical_attempt_id") == lost[-1]["physical_attempt_id"]
    assert _network_waits(main_call)[-1] == ("ended", "denial_round")
    assert loop_routes.round_unknown_attempt(run.usage, 2) == {}  # another round holds none of it


def test_the_earlier_wait_ends_with_its_own_row_and_no_card_opens_after_the_denial(main_call, monkeypatch):
    """The primary loses two replies and declines on another account, the spare reports quota. The earlier transport
    wait ends with its own durable row and is not carried into any probe; no quota card opens for the spare."""
    run = _scripted_round(main_call, monkeypatch, [MODEL, SIBLING],
                         {A: [_LOST, _LOST, _DENIED, _says("never")], B: [_QUOTA, _says("spare")]}, accounts=("account-b", "account-c"))
    waits = _network_waits(main_call)
    assert run.text != "spare" and run.cards == 0, (run.models, run.notes, waits)
    assert waits.count(("ended", "denial_round")) == 1 and waits.index(("ended", "denial_round")) == len(waits) - 1, waits
    assert run.waits == [4.0] and [model for model, _account in run.sent] == [A, A, A], (run.waits, run.sent)


def test_an_earlier_lost_reply_outranks_a_deferred_quota_when_the_reserve_stops_the_walk(main_call, monkeypatch):
    """The primary loses a reply and its granted continuation declines. The lost attempt stays outstanding: the walk
    sends neither spare. Its terminal keeps the unknown liability and names the later typed refusal separately."""
    from ouroboros.llm_claudexor import CODEX_CONTENT_POLICY_DISPLAY

    def steps(tools):
        def quota():
            tools._ctx.task_metadata["deadline_at"] = (datetime.now(timezone.utc) + timedelta(seconds=20)).isoformat()
            return _QUOTA
        return {A: [_LOST, _DENIED, _says("never")], B: [quota], C: [_says("third")]}

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], steps, accounts=("account-b", "account-c", "account-d"))
    assert [model for model, _account in run.sent] == [A, A] and run.text not in ("never", "third"), (run.sent, run.waits)  # B's quota was not dispatched
    assert run.waits == [4.0] and run.cards == 0 and not run.usage.get("_last_llm_resource_refusal"), (run.waits, run.cards)  # the spare was never asked
    lost = [row for row in run.usage["llm_call_refs"] if row.get("failure_code") == "provider_outcome_unknown"]
    assert lost and run.source == UNKNOWN and run.usage["_pending_transport_outcome"]["physical_attempt_id"] == lost[-1]["physical_attempt_id"], (
        run.source, run.usage.get("_pending_transport_outcome"), run.usage.get("reason_code"))
    assert run.usage.get("reason_code") == "provider_unavailable" and ("ended", "denial_round") in _network_waits(main_call)
    notice = run.usage["terminal_provider_notice"]
    assert "1 lost answer; unreported cost remains unknown." in notice
    assert CODEX_CONTENT_POLICY_DISPLAY in notice and "Synthetic refusal text" not in notice and "cyber_policy" not in notice


def test_a_round_without_a_typed_denial_resolves_no_binding_for_its_sends(monkeypatch):
    """With no timed hold, the walk needs no live revision lookup; the ordinary denial gate needs no route lookup."""
    _denial, refusal = _refusal_rows()
    usage = {"execution_id": "e", "llm_call_refs": [{**refusal, "requested_profile": "account-b"}]}

    def resolve(*_args, **_kw):
        raise AssertionError("a round without a typed denial resolved a binding")

    monkeypatch.setattr("ouroboros.loop_routes._binding", resolve)
    monkeypatch.setattr("ouroboros.failure_classification.live_retry_binding", resolve)
    remote = __import__("types").SimpleNamespace(overrides={"main": {"model": "claudexor@remote::codex=exact-model", "use_local": False,
                                                                     "model_account_override": "account-b"}})
    model = remote.overrides["main"]["model"]
    assert loop_routes.walk_route_hold((model, False, "account-b"), RecoveryRoutes(usage, 5)) is None
    assert not declined_send(usage, model, False, "main", remote, 5)


def test_a_lost_reply_of_an_earlier_round_holds_no_route_back_in_a_later_denial_round(main_call, monkeypatch):
    """In the first round the primary refuses and the first spare loses its reply; the third spare's tool call
    ends that round with the spare's attempt still pending. In the second round the acting third spare refuses and the
    primary declines: only this round's rows decide, so the first spare is asked again and answers."""
    def tool_call():
        return result(), "response_received"

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_BAD, _DENIED, _says("never")], B: [_LOST, _says("second")], C: [tool_call, _BAD, _says("third")]})
    assert run.text == "second" and run.models[:6] == [A, B, C, C, A, B], (run.sent, run.notes, [
        (row.get("round_id"), row.get("model"), row.get("failure_code") or "ok") for row in run.usage["llm_call_refs"]])
    rounds = {row.get("round_id") for row in run.usage["llm_call_refs"] if row.get("failure_code") == "provider_outcome_unknown"}
    assert len(rounds) == 1  # only the first round holds a lost reply


def test_a_skipped_send_names_its_denials_own_dated_row_under_another_spelling():
    """Provenance: a denial recorded under the picker's spelling is met by a send under the short one; the marker carries
    that row's id, and the row it names is the dated one, whatever the spelling."""
    denial, _refusal = _refusal_rows()
    denial = {**denial, "model": "claudexor@default::codex=exact-model", "llm_call_id": "a-1", "ts": "2026-12-16T10:00:01+00:00"}
    usage = {"execution_id": "e", "llm_call_refs": [denial], "_last_llm_error_kind": "codex_content_policy_denied"}
    main = __import__("types").SimpleNamespace(overrides={"main": {"model": "claudexor::codex=exact-model", "use_local": False}})
    assert declined_send(usage, "claudexor::codex=exact-model", False, "main", main, 5)
    marker = usage[UNSENT_DECLINE_KEY]
    assert marker["refusal_id"] == "a-1" and marker["route"][-1] == "exact-model"
    assert recorded_denial(usage, marker, "claudexor::codex=exact-model", 5) is denial
    assert _WORDS not in json.dumps(usage)


class _Visited(list):
    """The accumulated call records, counting every row a reader visits by iteration, reversal or indexing."""

    visits = 0

    def __iter__(self):
        for index in range(len(self)):
            _Visited.visits += 1
            yield list.__getitem__(self, index)

    def __reversed__(self):
        for index in range(len(self) - 1, -1, -1):
            _Visited.visits += 1
            yield list.__getitem__(self, index)

    def __getitem__(self, index):
        _Visited.visits += 1
        return list.__getitem__(self, index)


def test_each_round_reads_its_own_rows_and_never_walks_the_answered_history():
    """A thousand answered rounds and no failure among them: the round's per-call gate, its route selection and its unknown
    reads stop at the earlier round's rows, so the history is never walked back for a failure (a few rows per read)."""
    refs, usage = _Visited(), {"execution_id": "e"}
    usage["llm_call_refs"], reads = refs, 0

    for round_idx in range(1, 1001):
        refs.append({"execution_id": "e", "round_id": f"e:round:{round_idx}", "model": SIBLING, "llm_call_id": f"call-{round_idx}"})
        assert loop_routes.walk_route_hold((SIBLING, False, ""), RecoveryRoutes(usage, round_idx)) is None
        assert loop_routes.sendable_routes(usage, [(SIBLING, "fallback:0", False, False)], None, round_idx) == [(SIBLING, "fallback:0", False, False)]
        assert loop_routes.declined_in_round(usage, round_idx) is False
        assert loop_routes.round_unknown_attempt(usage, round_idx) == {}
        assert loop_routes.unknown_after_denial(usage, round_idx) == {} and loop_routes.unknown_after_denial(usage) == {}
        reads += 6
    assert refs.visits <= 10 * reads, refs.visits
