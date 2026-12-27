"""A round another model answered is discarded and asked again, never accepted."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from ouroboros import llm_claudexor as transport
from ouroboros import usage_accounting as ua
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.llm import LLMClient
from ouroboros.llm_messages import drop_source_native_messages
from ouroboros.llm_substitution import stamp_substitutions
from ouroboros.loop_llm_call import classify_llm_exception, provider_no_call_source
from ouroboros.loop_llm_call import _COOLDOWN_ERROR_KINDS, _take_response_facts
from ouroboros.loop_transport import (
    emit_model_substitution, fallback_chain_allowed, provider_recovery_hint,
)
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.transport_custody import single_physical_send

from tests._native_model_testing import ANOTHER_MODEL, Gateway, MODEL, ROUTE, result, substituted
from tests._usage_store_testing import ledger_rows

OTHER_ACCOUNT = {**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """The transport harness of `test_llm_claudexor`, with its own data root."""
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY, raising=False)
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.001)
    gateway = Gateway()
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kw: gateway)
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="task-one", root_task_id="task-one")):
        yield root, gateway, LLMClient()


def events(root, kind):
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == kind]


def call(client, messages=None):
    return client.chat(messages or [{"role": "user", "content": "go"}], MODEL, None, "high")


def test_substituted_round_is_discarded_and_asked_again(setup, monkeypatch):
    root, gateway, client = setup
    gateway.results = [substituted(), result()]
    gateway.dispatch = ["response_received"] * 2
    messages = [{"role": "user", "content": "go"}]
    message, usage = call(client, messages)
    # The accepted answer is the second generation, and the first one is gone.
    assert message["content"] == "Ответ 🐍"
    assert usage["claudexor"]["route"]["model"] == "exact-model"
    assert len(gateway.creates) == 2 and len(set(gateway.creates)) == 2
    assert len(gateway.acks) == 2  # the discarded bytes are acknowledged like any other
    disclosed, = usage["claudexor"]["substituted"]
    assert {key: disclosed[key] for key in ("requested", "observed", "account", "disposition")} == {
        "requested": "exact-model", "observed": "cheaper-model",
        "account": "account-a", "disposition": "redo"}
    # The discarded bytes are only evidence while custody says they are there.
    assert disclosed["result_custody"]["state"] == "acknowledged"
    row, = events(root, "model_served_mismatch")
    assert row["result_custody"]["state"] == "acknowledged"
    assert row["requested"] == "exact-model" and row["observed"] == "cheaper-model"
    assert row["disposition"] == "redo" and row["redo"] == 1 and row["redos"] == 2
    assert row["discarded_usage"] == {"input_tokens": 20, "output_tokens": 7, "cached_input_tokens": 12}
    assert row["task_id"] == "task-one" and row["physical_attempt_id"]
    # Two settled physical attempts: the discarded generation was paid for too.
    rows = ledger_rows(root)
    assert len(rows) >= 2 and all(row["state"] == "settled" for row in rows)
    from ouroboros.route_inspection import inspect_route

    monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert (stats["settled_calls"], stats["accepted_calls"], stats["failed_calls"]) == (2, 1, 1)
    assert next(r for r in rows if r["attempt_id"] == row["physical_attempt_id"])["model_response"] == {
        "outcome": "failed", "cause": "model_substituted"}
    assert stats["duration_samples"] == 1


def test_substitution_remains_a_failure_if_its_bill_cannot_be_settled(setup, monkeypatch):
    from ouroboros.route_inspection import inspect_route

    root, gateway, client = setup
    gateway.results = [substituted(), result()]
    gateway.dispatch = ["response_received"] * 2
    settle = ua.settle_attempt

    def lose_first(reservation, usage, **kwargs):
        if reservation.attempt_id == gateway.creates[0]:
            raise OSError("first settlement unavailable")
        return settle(reservation, usage, **kwargs)

    monkeypatch.setattr(ua, "settle_attempt", lose_first)
    assert call(client)[1]["claudexor"]["route"]["model"] == "exact-model"
    first, second = ledger_rows(root)
    assert (first["state"], second["state"]) == ("unresolved", "settled")
    assert first["model_response"] == {"outcome": "failed", "cause": "model_substituted"}
    monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (1, 1, 0)
    assert stats["settled_calls"] == stats["duration_samples"] == 1


def test_second_request_drops_the_substituting_account_preference(setup):
    root, gateway, client = setup
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "earlier",
         "nativeContinuation": {"route": dict(ROUTE), "format": "codex.responses.v1",
                                "payload": [{"type": "reasoning"}]}},
        {"role": "user", "content": "second"},
    ]
    gateway.results = [substituted(), result(route=OTHER_ACCOUNT)]
    gateway.dispatch = ["response_received"] * 2
    client.chat(history, MODEL, None, "high")
    first, second = (payload for payload, _ in gateway.uploads)
    # The first request prefers the account the conversation ran on; the redo
    # names none, so the engine alone decides where it lands. Nothing else changes.
    assert first["account"] == {"mode": "auto", "preferredProfileId": "account-a"}
    assert second == {**first, "account": {"mode": "auto"}}


def test_exhausted_redos_refuse_instead_of_returning_the_other_model(setup, monkeypatch):
    root, gateway, client = setup
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 1)
    gateway.results = [substituted(), substituted(OTHER_ACCOUNT)]
    gateway.dispatch = ["response_received"] * 2
    with pytest.raises(transport.ClaudexorModelError) as raised:
        call(client)
    error = raised.value
    assert error.code == "model_substituted" and error.retryable is False
    assert error.problem["context"] == {"requested_model": "exact-model",
                                        "observed_model": "cheaper-model",
                                        "reason": "redos_exhausted", "redos": 1}
    assert "cheaper-model" in str(error) and error.route["credentialProfileId"] == "account-b"
    assert len(gateway.creates) == 2  # one redo, then the refusal
    assert [row["disposition"] for row in events(root, "model_served_mismatch")] == ["redo", "redos_exhausted"]


def test_an_account_that_answers_so_twice_ends_the_redos(setup):
    """With one account every redo lands on it again, and each is a whole answer of the subscription for nothing."""
    root, gateway, client = setup
    gateway.results, gateway.dispatch = [substituted(), substituted(), result()], ["response_received"] * 3
    with pytest.raises(transport.ClaudexorModelError) as raised:
        call(client)
    assert raised.value.problem["context"]["reason"] == "redos_exhausted" and len(gateway.creates) == 2


def test_no_redo_is_spent_on_a_pinned_account(setup, monkeypatch):
    root, gateway, client = setup
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    gateway.results = [substituted()]
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "go"}], MODEL, None, "high", model_role="main")
    assert raised.value.problem["context"]["reason"] == "pinned_account"
    assert len(gateway.creates) == 1
    assert events(root, "model_served_mismatch")[0]["disposition"] == "pinned_account"


def test_no_redo_changes_the_bytes_of_an_admitted_candidate(setup):
    """A forced last answer may leave only as it was admitted: its own check refuses the redo."""
    root, gateway, client = setup
    gateway.results, gateway.dispatch = [substituted(), result()], ["response_received"] * 2
    judged = []

    def only_as_admitted(request):
        judged.append(request.candidate_raw_sha256)
        return len(judged) == 1

    with ua.bind_physical_attempt_context(None, only_as_admitted):
        with pytest.raises(transport.ClaudexorModelError) as raised:
            call(client)
    assert raised.value.code == "model_substituted" and raised.value.problem["context"] == {
        "requested_model": "exact-model", "observed_model": "cheaper-model", "reason": "admitted_candidate", "redos": 0}
    assert len(judged) == 2 and len(gateway.creates) == 1


def test_a_round_that_checks_its_sends_asks_again_too(setup):
    """Every ordinary round binds a check of size, and that was taken for a ban on the redo."""
    root, gateway, client = setup
    gateway.results, gateway.dispatch = [substituted(), result()], ["response_received"] * 2
    with ua.bind_physical_attempt_context(None, lambda request: True):
        message, _usage = call(client)
    assert message["content"] == "Ответ 🐍" and len(gateway.creates) == 2


@pytest.mark.parametrize("code, passes, uploaded", [
    pytest.param("daemon_descriptor_changed", 1, False, id="replaced"),
    pytest.param("daemon_unreachable", 1, False, id="silent"),
    pytest.param("daemon_stopping", 1, False, id="stopping"),
    pytest.param("daemon_recovery_only", 1, False, id="in recovery"),
    pytest.param("daemon_descriptor_changed", 2, False, id="replaced before the redo's repair"),
    pytest.param("daemon_descriptor_changed", 1, True, id="replaced between its upload and its create"),
])
def test_a_redo_no_engine_took_ends_the_call_as_the_answer_it_discarded(setup, monkeypatch, code, passes, uploaded):
    """A caller without a turn has no round to remember what it paid for: its repeat is a new call with all its redos. This
    one was already paid for: it ends as its own refusal, by the operation that was paid, and says what became
    of the redo."""
    root, gateway, client = setup
    gateway.results = [substituted(), result(outcome="failed", problem={
        "code": "auth_changed", "message": "Sign-in changed.", "context": {"generationStarted": False}}), result()]
    gateway.dispatch = ["response_received", "not_started", "response_received"]
    upload = gateway.upload_model_request

    def silent(*args, **kwargs):
        if len(gateway.uploads) == passes and not uploaded:
            raise ClaudexorUnavailable(code, "No engine answered.")
        return upload(*args, **kwargs)

    def held(invocation):
        if len(gateway.uploads) > passes:
            raise invocation.error({"code": code, "message": "Replaced before the create."})

    gateway.upload_model_request = silent
    monkeypatch.setattr(transport._ModelInvocation, "hold_row_engine", held)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        call(client)
    assert (raised.value.code, raised.value.operation_id, len(gateway.creates)) == ("model_substituted", "op-0", passes)
    assert [row["state"] for row in ledger_rows(root)] == ["settled", *["released"] * passes]
    usage, notes = {}, []
    stamp_substitutions(usage, raised.value)
    emit_model_substitution(usage, task_id="task-one", emit_progress=lambda text, **_meta: notes.append(text))
    assert "no engine took the request that asked again" in notes[0]


class _Round:
    """A loop's round of several calls: each enters with a slot of its own, made from what a saved state holds."""

    def __init__(self, client, gateway, monkeypatch, code):
        self.client, self.usage, upload, silent = client, {}, gateway.upload_model_request, iter([False, True])

        def refused_once(*args, **kwargs):  # the first redo reaches no engine
            if next(silent, False):
                raise ClaudexorUnavailable(code, "No engine answered.")
            return upload(*args, **kwargs)

        monkeypatch.setattr(gateway, "upload_model_request", refused_once)
        monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 1)

    def ask(self, round_id="run:round:1", model=MODEL, **chosen):
        slot, self.usage = transport.ModelTurnState(), json.loads(json.dumps(self.usage))
        slot.usage = self.usage
        history = [{"role": "user", "content": "first"},
                   {"role": "assistant", "content": "earlier", "nativeContinuation": {
                       "route": dict(ROUTE), "format": "codex.responses.v1", "payload": [{"type": "reasoning"}]}},
                   {"role": "user", "content": "second"}]
        measured = ua.PhysicalAttemptContext("owner_max", "max", "cold_estimate", "a-route", round_id, None, None, False, False)
        with ua.bind_physical_attempt_context(measured, lambda _request: True):
            return self.client.chat(history, model, None, "high", model_turn_state=slot, **chosen)

    def refused(self, *args, **chosen):
        with pytest.raises(transport.ClaudexorModelError) as raised:
            self.ask(*args, **chosen)
        return raised.value


NO_ENGINE = ("daemon_descriptor_changed", "daemon_unreachable", "daemon_stopping", "daemon_recovery_only")


@pytest.mark.parametrize("code", NO_ENGINE)
def test_a_later_call_of_a_round_buys_no_more_than_the_round_may(setup, monkeypatch, code):
    """The redo of an answer already paid for reached no engine. The round goes on, over a Pause and another model, with that
    answer counted, its account no longer preferred and its story told; the next round has a budget of its own."""
    root, gateway, client = setup
    asked = _Round(client, gateway, monkeypatch, code)
    another = {**OTHER_ACCOUNT, "model": "another-model"}
    gateway.results = [substituted(), result(route=another), substituted(OTHER_ACCOUNT), result()]
    gateway.dispatch = ["response_received"] * 4

    unsent, notes = asked.refused(), []
    assert (unsent.code, len(gateway.creates)) == (code, 1)
    stamp_substitutions(asked.usage, unsent)
    emit_model_substitution(asked.usage, task_id="task-one", emit_progress=lambda text, **_meta: notes.append(text))
    assert len(notes) == 1 and "cheaper-model" in notes[0] and "account-a" in notes[0]

    _message, usage = asked.ask(model=ANOTHER_MODEL)
    assert "substituted" not in usage["claudexor"]  # that model's own answer
    spent, again = asked.refused(), asked.refused()
    for refusal in (spent, again):
        assert refusal.code == "model_substituted"
        assert (refusal.problem["context"]["reason"], refusal.problem["context"]["redos"]) == ("redos_exhausted", 1)
    assert len(gateway.creates) == 3 and [row["disposition"] for row in events(root, "model_served_mismatch")] == [
        "redo", "redos_exhausted"]

    _message, usage = asked.ask("run:round:2")
    assert len(gateway.creates) == 4 and "substituted" not in usage["claudexor"]
    preferred = [payload["account"].get("preferredProfileId") for payload, _key in gateway.uploads]
    assert preferred == ["account-a", None, None, "account-a"]


def test_an_answer_of_a_later_call_tells_what_its_round_discarded(setup, monkeypatch):
    root, gateway, client = setup
    asked = _Round(client, gateway, monkeypatch, "daemon_unreachable")
    gateway.results, gateway.dispatch = [substituted(), result(route=OTHER_ACCOUNT)], ["response_received"] * 2
    asked.refused()
    message, usage = asked.ask()
    (told,) = usage["claudexor"]["substituted"]
    assert message["content"] == "Ответ 🐍" and len(gateway.creates) == 2
    assert (told["observed"], told["account"], told["disposition"]) == ("cheaper-model", "account-a", "redo")


@pytest.mark.parametrize("spent, words", [
    pytest.param(False, "asked again without naming an account", id="with a redo left"),
    pytest.param(True, "no further attempt was available", id="with none left"),
])
def test_a_model_the_round_left_is_told_beside_the_answer_of_another(setup, monkeypatch, spent, words):
    """The round went on with another model, as after a switch on a wait's card. What the first one was answered with is
    still told, once, and by its last outcome; the facts of the answering route say nothing of it."""
    root, gateway, client = setup
    asked = _Round(client, gateway, monkeypatch, "daemon_unreachable")
    gateway.results = [substituted(), *([substituted(OTHER_ACCOUNT)] if spent else []),
                       result(route={**OTHER_ACCOUNT, "model": "another-model"})]
    gateway.dispatch = ["response_received"] * len(gateway.results)
    asked.refused()
    if spent:
        assert asked.refused().code == "model_substituted"
    message, usage = asked.ask(model=ANOTHER_MODEL)
    _take_response_facts(usage, message, asked.usage)
    assert asked.usage["_model_substitutions"] == []  # what the window and the anchor of this answer are judged by
    notes = []
    for _ in range(2):
        emit_model_substitution(asked.usage, task_id="task-one", emit_progress=lambda text, **_meta: notes.append(text))
    (note,) = notes
    assert "cheaper-model answered instead of the requested exact-model" in note and words in note


def test_an_account_pinned_after_the_redos_are_spent_is_asked_once(setup, monkeypatch):
    """The limit holds back what the host does by itself, also once another model was tried in between. An account that gave
    none of the discarded answers and is pinned after them is a choice of the human's: one send, no repeat."""
    root, gateway, client = setup
    asked = _Round(client, gateway, monkeypatch, "daemon_unreachable")
    third, fourth = ({**ROUTE, "credentialProfileId": f"account-{name}", "accountFingerprint": f"fingerprint-{name}"}
                     for name in "cd")
    gateway.results = [substituted(), substituted(OTHER_ACCOUNT), result(route={**OTHER_ACCOUNT, "model": "another-model"}),
                       substituted(third), result(route=fourth)]
    gateway.dispatch = ["response_received"] * 5

    def reason(**chosen):
        refusal = asked.refused(**chosen)
        assert refusal.code == "model_substituted"
        return refusal.problem["context"]["reason"], len(gateway.creates)

    asked.refused()
    assert reason() == ("redos_exhausted", 2)
    asked.ask(model=ANOTHER_MODEL)
    assert reason() == ("redos_exhausted", 3)
    assert reason(model_account_override="account-a") == ("redos_exhausted", 3)  # it answered so already
    assert reason(model_account_override="account-c") == ("pinned_account", 4)
    assert reason(model_account_override="account-c") == ("pinned_account", 4)
    assert reason() == ("redos_exhausted", 4)
    message, usage = asked.ask(model_account_override="account-d")
    assert message["content"] == "Ответ 🐍" and len(gateway.creates) == 5
    assert [payload["account"] for payload, _key in gateway.uploads[3:]] == [
        {"mode": "pin", "profileId": "account-c"}, {"mode": "pin", "profileId": "account-d"}]
    assert [row["account"] for row in usage["claudexor"]["substituted"]] == ["account-a", "account-b", "account-c"]


def test_an_account_a_switch_names_again_is_asked_once_more(setup, monkeypatch):
    """The pinned account answered as another model, so no repeat goes there by itself. My human naming that same account on
    a card is a new choice: one send, still owed if no engine took it. Another wrong answer ends it; a new Switch may ask."""
    from types import SimpleNamespace

    from ouroboros.loop_routes import owner_switch

    _root, gateway, client = setup
    asked = _Round(client, gateway, monkeypatch, "daemon_unreachable")  # the second request reaches no engine
    gateway.results, gateway.dispatch = [substituted(), substituted(), result()], ["response_received"] * 3

    def pinned():
        refusal = asked.refused(model_account_override="account-a")
        return refusal.code, ((refusal.problem or {}).get("context") or {}).get("reason"), len(gateway.creates)

    def switch(account, model=MODEL):
        entry = {"model": model, "use_local": False, "model_account_override": account}
        owner_switch(SimpleNamespace(), asked.usage, "main", SimpleNamespace(overrides={"main": entry}), None)

    spent = ("model_substituted", "pinned_account")
    assert pinned() == pinned() == (*spent, 1)
    for other in (("account-b",), ("",), ("account-a", ANOTHER_MODEL)):  # another account, Auto, another model
        switch(*other)
        assert pinned() == (*spent, 1)
    switch("account-a")
    code, _reason, creates = pinned()
    assert (code, creates) == ("daemon_unreachable", 1)
    assert pinned() == pinned() == (*spent, 2)
    held = {"model": MODEL, "use_local": False, "model_account_override": "account-a"}
    owner_switch(SimpleNamespace(), asked.usage, "main", SimpleNamespace(overrides={"main": held}), held)  # a Retry
    assert pinned() == (*spent, 2)
    switch("account-a")
    message, _usage = asked.ask(model_account_override="account-a")
    assert message["content"] == "Ответ 🐍" and len(gateway.creates) == 3


def test_a_redo_never_spends_a_send_its_caller_still_needs(setup):
    root, gateway, client = setup
    gateway.results = [substituted()]
    # A packet review or a density probe owns its sends for its own rail: the
    # last one must stay available for the repair that rail is going to make.
    with ua.physical_attempt_limit(1):
        with pytest.raises(transport.ClaudexorModelError) as raised:
            call(client)
    assert raised.value.problem["context"]["reason"] == "send_budget_spent"
    assert len(gateway.creates) == 1
    assert events(root, "model_served_mismatch")[0]["disposition"] == "send_budget_spent"


def test_a_redo_uses_a_send_the_caller_can_still_spare(setup):
    root, gateway, client = setup
    gateway.results = [substituted(), result()]
    gateway.dispatch = ["response_received"] * 2
    with ua.physical_attempt_limit(2):
        message, _usage = call(client)
    assert message["content"] == "Ответ 🐍" and len(gateway.creates) == 2


def test_strict_single_send_keeps_the_typed_model_mismatch(setup, monkeypatch):
    root, gateway, client = setup
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 1)
    gateway.results = [substituted(), result()]
    gateway.dispatch = ["response_received"] * 2
    messages = [{"role": "user", "content": "go"}]
    with single_physical_send(lambda _reservation: None), pytest.raises(transport.ClaudexorModelError) as raised:
        call(client, messages)
    assert raised.value.code == "model_substituted" and not raised.value.retryable
    assert raised.value.problem["context"]["reason"] == "send_budget_spent"
    assert raised.value.physical_attempt_capture is not None
    assert len(gateway.creates) == len(gateway.acks) == 1
    row, = events(root, "model_served_mismatch")
    assert row["disposition"] == "send_budget_spent" and row["result_custody"]["state"] == "acknowledged"


def test_strict_no_start_reaches_the_caller_without_adapter_repair(setup):
    _, gateway, client = setup
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "earlier",
         "nativeContinuation": {"route": dict(ROUTE), "format": "codex.responses.v1",
                                "payload": [{"type": "reasoning"}]}},
        {"role": "user", "content": "second"},
    ]
    gateway.results = [result(outcome="failed", route=OTHER_ACCOUNT,
                              problem={"code": "invalid_continuation", "message": "different account"}), result()]
    gateway.dispatch = ["not_started", "response_received"]
    with single_physical_send(lambda _reservation: None), pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        call(client, history)
    assert raised.value.code == "invalid_continuation"
    assert raised.value.physical_attempt_capture.state == "released"
    assert len(gateway.creates) == len(gateway.uploads) == 1


def test_every_redo_of_one_call_carries_no_account_preference(setup, monkeypatch):
    """Not just the first redo: a single remembered profile let the second ask
    for the account that had already substituted."""
    root, gateway, client = setup
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 2)
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "earlier",
         "nativeContinuation": {"route": dict(ROUTE), "format": "codex.responses.v1",
                                "payload": [{"type": "reasoning"}]}},
        {"role": "user", "content": "second"},
    ]
    gateway.results = [substituted(), substituted({**ROUTE, "credentialProfileId": "account-c"}), result(route=OTHER_ACCOUNT)]
    gateway.dispatch = ["response_received"] * 3
    client.chat(history, MODEL, None, "high")
    accounts = [payload["account"] for payload, _ in gateway.uploads]
    assert accounts == [{"mode": "auto", "preferredProfileId": "account-a"},
                        {"mode": "auto"}, {"mode": "auto"}]


def test_a_redo_that_changes_account_spends_the_one_continuation_repair_and_recovers(setup, monkeypatch):
    """The real engine refuses a redo it routed to another account before sending it.

    The history's continuations are bound to the account that substituted, so the
    engine answers the redo with a no-start `invalid_continuation` naming the new
    account. That is the transport's ordinary one-shot repair, not a second
    substitution: it must neither spend a redo nor bring the old preference back,
    and the loop bound must still leave room for the redo after it.
    """
    root, gateway, client = setup
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 2)
    third = {**ROUTE, "credentialProfileId": "account-c", "accountFingerprint": "fingerprint-c"}
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "earlier",
         "nativeContinuation": {"route": dict(ROUTE), "format": "codex.responses.v1",
                                "payload": [{"type": "reasoning"}]}},
        {"role": "user", "content": "second"},
    ]
    refused = result(outcome="failed", route=OTHER_ACCOUNT,
                     problem={"code": "invalid_continuation", "message": "different account"})
    gateway.results = [substituted(), refused, substituted(OTHER_ACCOUNT), result(route=third)]
    gateway.dispatch = ["response_received", "not_started", "response_received", "response_received"]
    message, usage = client.chat(history, MODEL, None, "high")
    assert message["content"] == "Ответ 🐍" and len(gateway.creates) == 4
    sent = [payload for payload, _ in gateway.uploads]
    assert [payload["account"] for payload in sent] == [
        {"mode": "auto", "preferredProfileId": "account-a"}, {"mode": "auto"}, {"mode": "auto"}, {"mode": "auto"}]
    # The repair dropped the old account's continuation and kept the words.
    assert "nativeContinuation" in sent[1]["messages"][1]
    assert all("nativeContinuation" not in row for row in sent[2]["messages"] + sent[3]["messages"])
    assert sent[3]["messages"][1]["content"] == "earlier"
    assert [row["disposition"] for row in usage["claudexor"]["substituted"]] == ["redo", "redo"]
    assert [row["account"] for row in usage["claudexor"]["substituted"]] == ["account-a", "account-b"]
    assert len(events(root, "native_continuation_reset")) == 1
    assert len(events(root, "model_served_mismatch")) == 2


def test_a_repair_after_a_redo_never_brings_the_account_preference_back(setup, monkeypatch):
    """A no-start repair rebuilds the request from the caller's parameters.

    Without the redo's decision carried on those parameters, the rebuilt request
    would read the history again and prefer the account that had just answered
    with the wrong model, and the engine honours a preference before its ranking.
    """
    from tests.test_processing_claudexor import receipt, refusal

    root, gateway, client = setup
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "")
    monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "{}")
    monkeypatch.setattr(transport, "model_sources", lambda **kwargs: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "fast", "economy"]}]})
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "earlier",
         "nativeContinuation": {"route": dict(ROUTE), "format": "codex.responses.v1",
                                "payload": [{"type": "reasoning"}]}},
        {"role": "user", "content": "second"},
    ]
    gateway.results = [substituted(), refusal("fast", "unsupported"), {**result(), "processing": receipt()}]
    gateway.dispatch = ["response_received"] * 3
    client.chat(messages=history, model=MODEL, processing_preference="fast")
    accounts = [payload["account"] for payload, _ in gateway.uploads]
    assert accounts == [{"mode": "auto", "preferredProfileId": "account-a"}, {"mode": "auto"}, {"mode": "auto"}]
    assert gateway.uploads[2][0]["options"]["processingPreference"] == "standard"


def test_the_account_preference_is_dropped_from_the_redo(setup):
    root, gateway, client = setup
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "earlier",
         "nativeContinuation": {"route": dict(ROUTE), "format": "codex.responses.v1",
                                "payload": [{"type": "reasoning"}]}},
        {"role": "user", "content": "second"},
    ]
    gateway.results = [substituted(), result(route=OTHER_ACCOUNT)]
    gateway.dispatch = ["response_received"] * 2
    client.chat(history, MODEL, None, "high")
    first, second = (payload for payload, _ in gateway.uploads)
    assert first["account"] == {"mode": "auto", "preferredProfileId": "account-a"}
    assert second["account"] == {"mode": "auto"}


@pytest.mark.parametrize("case", [
    "confirmed", "useful-incomplete", "substituted", "other-source", "other-model",
    "unobserved", "received-refusal", "missing-message",
])
def test_only_the_generation_its_own_model_produced_teaches_a_density(setup, monkeypatch, case):
    """Accounting and reviewer sizing read different evidence from the same physical reply."""
    from ouroboros import capability_evidence as ce
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target

    root, gateway, client = setup
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 0)
    tokenizer = target_scope(resolve_target(MODEL))
    assert tokenizer

    route = {
        "other-source": {**ROUTE, "source": "other-source"},
        "other-model": {**ROUTE, "model": "other-model"},
        "unobserved": {**ROUTE, "model": None},
    }.get(case, OTHER_ACCOUNT)
    if case == "substituted":
        reply = substituted()
    elif case == "received-refusal":
        reply = result(outcome="failed", route=route, problem={
            "code": "provider_failed", "message": "Controlled terminal provider failure.",
            "retryable": False, "context": {"httpStatus": 502},
        })
    elif case == "useful-incomplete":
        reply = result(outcome="incomplete", route=route, problem={
            "code": "provider_incomplete", "context": {"reason": "max_output_tokens"},
        })
        reply["message"] = {"role": "assistant", "content": "OK"}
    else:
        reply = result(route=route)
    if case in {"received-refusal", "missing-message"}:
        reply["message"] = None
    # These counters are large enough to teach if the response qualifies.
    reply["usage"].update(input_tokens=32_000, cached_input_tokens=9_000)
    reply["cost"].update(knowledge="exact", cashUsd=0.25)
    gateway.results = [reply]
    gateway.dispatch = ["response_received"]
    messages = [{"role": "user", "content": "word " * 16_000}]

    if case in {"substituted", "received-refusal", "missing-message"}:
        with pytest.raises(transport.ClaudexorModelError) as raised:
            call(client, messages)
        error = raised.value
        assert not isinstance(error, transport.ClaudexorModelNotDispatched)
        assert not error.retryable and error.route == reply["route"]
        if case == "substituted":
            assert error.code == "model_substituted"
            assert error.problem["context"]["reason"] == "redos_exhausted"
        elif case == "received-refusal":
            assert error.code == "provider_failed" and error.provider_response_received
        else:
            assert error.code == "response_rejected" and error.stream_rejected
        capture = error.physical_attempt_capture
    else:
        message, usage = call(client, messages)
        assert message["content"] == reply["message"]["content"]
        assert usage["claudexor"]["route"] == route
        assert not events(root, "model_served_mismatch")
        if case == "useful-incomplete":
            assert usage["claudexor"]["outcome"] == "incomplete"
            assert usage["response_finish_reason"] == "length"
        capture = ua.last_physical_attempt_capture()

    assert len(gateway.creates) == len(gateway.acks) == 1
    (sent, _), = gateway.uploads
    assert sent["source"] == ROUTE["source"] and sent["model"] == ROUTE["model"]
    row, = ledger_rows(root)
    assert capture.attempt_id == row["attempt_id"]
    assert capture.state == row["state"] == "settled" and row["prompt_tokens"] == 32_000
    assert row["cached_tokens"] == 9_000 and row["cost_usd"] == 0.25 and row["cost_final"] is True
    chars = 4 * capture.prompt_tokens_bounded_estimate
    assert ce._density_of(chars, row["prompt_tokens"]) > 0

    entries = ce._read(root).get("token_density", {})
    _, density_source = ce.resolve_review_token_density(root, MODEL, tokenizer=tokenizer)
    if case in {"confirmed", "useful-incomplete"}:
        assert capture.density_scope == tokenizer
        assert density_source == "measured"
        assert set(entries) == {tokenizer}
        pair, = entries[tokenizer]["pairs"]
        assert (pair["prompt_chars"], pair["prompt_tokens"], pair["basis"]) == (
            chars, 32_000, ce.MAIN_DENSITY_BASIS,
        )
    else:
        assert entries == {}
        assert capture.density_scope == ""
        assert density_source == "cold_conservative"


def test_remote_density_requires_the_engine_the_target_bound(setup, monkeypatch):
    """A consented new engine under the old name may return a paid reply but cannot warm the old key."""
    from ouroboros import capability_evidence as ce
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY

    root, gateway, _ = setup
    model = "claudexor@vps::codex=exact-model"
    first_row = {"name": "vps", "ssh_host": "fixture-a", "engine_home": "/fixture/engine", "trusted": True}
    trust = {"store": "fixture-store", "principal": "fixture-principal"}

    def target_for(row, trusted=trust):
        return resolve_target(model, {ENGINE_CONNECTIONS_KEY: [row], TRUST_KEY: {"vps": trusted}})

    moved_row = {**first_row, "ssh_host": "fixture-b"}
    before, after = target_for(first_row), target_for(moved_row)
    old_key, new_key = target_scope(before), target_scope(after)
    assert old_key and new_key and old_key != new_key
    assert old_key != target_scope(resolve_target(MODEL))
    assert old_key != target_scope(target_for(first_row, {**trust, "store": "replacement-store"}))
    assert target_scope(target_for(first_row, trust["store"])) == ""  # legacy trust names no SSH principal

    monkeypatch.setattr(transport, "metadata_gateway", lambda name, **_: gateway if name == "vps" else None)
    monkeypatch.setattr("ouroboros.remote_recipients.admit_send", lambda *_a, **_k: None)  # both engines consented
    gateway.results = [result(route=route, cash=0.25, knowledge="exact") for route in (ROUTE, OTHER_ACCOUNT, OTHER_ACCOUNT)]
    gateway.dispatch = ["response_received"] * 3
    for reply in gateway.results:
        reply["usage"].update(input_tokens=32_000, cached_input_tokens=9_000)
    messages = [{"role": "user", "content": "word " * 16_000}]
    for target, actual, credited in ((before, first_row, old_key), (before, moved_row, ""), (after, moved_row, new_key)):
        gateway.engine_ref = {"kind": "remote", "connection": actual["name"], "ssh_host": actual["ssh_host"],
                              "engine_home": actual["engine_home"], **trust}
        message, usage = transport.chat_claudexor(dict(target), messages, None, reasoning_effort="high")
        assert message["content"] and usage["prompt_tokens"] == 32_000
        assert ua.last_physical_attempt_capture().density_scope == credited
        expected = {old_key, new_key} if credited == new_key else {old_key}
        assert set(ce._read(root)["token_density"]) == expected
    assert [row["cost_usd"] for row in ledger_rows(root)] == [0.25] * 3
    assert len(gateway.creates) == len(gateway.acks) == gateway.catalog_reads == 3
    assert all(b"fixture-principal" not in raw and b"fixture-store" not in raw for raw in gateway.uploaded_bytes)


def test_a_failed_acknowledgement_is_disclosed_rather_than_assumed(setup):
    root, gateway, client = setup
    gateway.results = [substituted(), result()]
    gateway.dispatch = ["response_received"] * 2
    gateway.ack_error = RuntimeError("ACK reply lost")
    message, usage = call(client)
    assert message["content"] == "Ответ 🐍"  # the round still recovers
    custody = usage["claudexor"]["substituted"][0]["result_custody"]
    assert custody["state"] == "pending" and custody["reason"] == "RuntimeError"
    assert events(root, "model_served_mismatch")[0]["result_custody"]["reason"] == "RuntimeError"


def test_a_redo_never_starts_once_the_owner_window_is_spent(setup, monkeypatch):
    from ouroboros import model_wait

    root, gateway, client = setup
    gateway.results = [substituted()]
    now = [100.0]
    monkeypatch.setattr(model_wait, "monotonic_now", lambda slot=None: now[0])
    read_result = gateway.get_model_result

    def expire_on_response(*args, **kwargs):
        response = read_result(*args, **kwargs)
        now[0] = 111.0  # the first paid response consumes the window, regardless of control polls
        return response

    monkeypatch.setattr(gateway, "get_model_result", expire_on_response)
    with model_wait.execution_deadline_scope(110.0):
        with pytest.raises(transport.ClaudexorModelError) as raised:
            call(client)
    assert raised.value.problem["context"]["reason"] == "deadline_spent"
    assert len(gateway.creates) == 1
    assert len(gateway.acks) == 1
    assert events(root, "model_served_mismatch")[0]["disposition"] == "deadline_spent"


def test_an_unknown_outcome_is_never_treated_as_a_substitution(setup):
    root, gateway, client = setup
    substitute = substituted()
    gateway.results = [substitute]
    gateway.dispatch = ["unknown"]
    with pytest.raises(transport.ClaudexorModelError) as raised:
        call(client)
    # An operation whose outcome nobody knows must not become a discarded
    # answer: the rail would be re-asking a round that may still be running.
    assert raised.value.code == "model_outcome_unknown"
    assert not events(root, "model_served_mismatch") and len(gateway.creates) == 1


def test_unknown_claudexor_outcome_is_not_a_loopback_provider_failure(setup):
    """The local daemon's address says nothing about the remote model's outcome."""
    _root, gateway, client = setup
    gateway.results = [substituted()]
    gateway.dispatch = ["unknown"]
    with pytest.raises(transport.ClaudexorModelError) as raised:
        call(client)
    error = raised.value
    assert error.__cause__ is None and error.physical_attempt_capture.route_is_loopback is False


def test_a_discarded_generation_never_becomes_the_live_turn(setup, monkeypatch):
    root, gateway, client = setup
    monkeypatch.setattr(transport, "owned_engine_version", lambda: "3.12.5")
    slot = transport.ModelTurnState()
    gateway.results = [substituted(), result()]
    gateway.dispatch = ["response_received"] * 2
    gateway.results[0]["nativeContinuation"] = {
        "route": dict(ROUTE), "format": "codex.turn.v1", "payload": {"turnState": "discarded"}}
    gateway.results[1]["nativeContinuation"] = {
        "route": dict(ROUTE), "format": "codex.turn.v1", "payload": {"turnState": "accepted"}}
    client.chat([{"role": "user", "content": "go"}], MODEL, None, "high", model_turn_state=slot)
    # Only the accepted generation owns the live turn; the discarded one would
    # have carried the substituting route straight back into the redo.
    assert slot.envelope == gateway.results[1]["nativeContinuation"]


def test_an_incomplete_answer_from_another_model_is_refused_too(setup, monkeypatch):
    root, gateway, client = setup
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 0)
    gateway.results = [substituted(outcome="incomplete")]
    gateway.dispatch = ["response_received"]
    with pytest.raises(transport.ClaudexorModelError) as raised:
        call(client)
    assert raised.value.code == "model_substituted"
    assert raised.value.problem["context"]["reason"] == "redos_exhausted"


def test_an_ordinary_answer_is_untouched_and_an_unknown_model_is_not_a_mismatch(setup):
    root, gateway, client = setup
    plain = result()
    plain["modelMismatch"] = None
    gateway.results = [plain]
    message, usage = call(client)
    assert message["content"] == "Ответ 🐍" and "substituted" not in usage["claudexor"]
    assert len(gateway.creates) == 1 and not events(root, "model_served_mismatch")


def test_the_refusal_is_its_own_kind_that_rotates_without_cooling_the_model():
    error = transport.ClaudexorModelError(
        {"code": "model_substituted", "message": "another model answered",
         "context": {"requested_model": "a", "observed_model": "b"}})
    classified = classify_llm_exception(error)
    assert classified.kind == "model_substituted" and classified.retry_same_request is False
    assert classified.provider_code == "model_substituted"
    # A substituting account must never cool the model the owner asked for, and
    # the configured chain stays available once the redos are spent.
    assert "model_substituted" not in _COOLDOWN_ERROR_KINDS
    assert fallback_chain_allowed(object(), "model_substituted", None, {}) is True


@pytest.mark.parametrize("usage, expected", [
    ({"_last_llm_error_kind": "model_substituted"}, "different model than the one requested"),
    ({"_last_llm_error_kind": "model_substituted"}, "ranks this one lower"),
    ({"_last_llm_error_kind": "bad_request", "_last_llm_provider_code": "invalid_continuation"},
     "refused the stored continuation"),
])
def test_the_owner_terminal_names_the_real_refusal(usage, expected):
    assert expected in provider_recovery_hint(usage)


def test_a_same_route_refusal_is_not_asked_a_second_time():
    for usage in ({"_last_llm_error_kind": "model_substituted"},
                  {"_last_llm_error_kind": "bad_request", "_last_llm_provider_code": "invalid_continuation"},
                  {"_last_llm_error_kind": "bad_request", "_last_llm_failure": {"provider_code": "model_capability_refused"}}):
        source, wall = provider_no_call_source(usage, deadline_exhausted=False)
        assert source == "same_route_refusal_no_resend" and wall is False
    # An ordinary refusal keeps its one salvage call, also after an earlier capability refusal.
    assert provider_no_call_source({"_last_llm_error_kind": "bad_request"}, deadline_exhausted=False) == ("", False)
    assert provider_no_call_source({"_last_llm_error_kind": "bad_request", "_last_llm_provider_code": "model_capability_refused",
                                    "_last_llm_failure": {"provider_code": None}}, deadline_exhausted=False) == ("", False)


_RECEIVED = {"attempt_custody_state": "settled", "attempt_end_known": True}
_FIELD = {"failure_code": "bad_request", "provider_code": "unsupported_parameter", "status_code": 400, **_RECEIVED}
_SERVER = {"failure_code": "provider_transient", "provider_code": "server_error", "status_code": 503, **_RECEIVED}


@pytest.mark.parametrize(("usage", "barred"), [
    pytest.param({"_last_llm_failure": _FIELD}, True, id="acting-route-refused-a-field"),
    pytest.param({"_acting_route_failure": _FIELD, "_last_llm_failure": _SERVER}, True, id="field-then-fallback-server-error"),
    pytest.param({"_acting_route_failure": _SERVER, "_last_llm_failure": _FIELD}, False, id="server-error-then-fallback-field"),
    pytest.param({"_last_llm_failure": {**_FIELD, "provider_code": "400"}}, False, id="bare-400-names-no-field"),
    pytest.param({"_last_llm_failure": {**_FIELD, "failure_code": "context_overflow"}}, False, id="size-has-its-rails"),
    pytest.param({"_last_llm_failure": {**_FIELD, "attempt_custody_state": "released", "attempt_end_known": False}},
                 False, id="unsent-is-no-refusal"),
    pytest.param({"terminal_provider_cause": "bad_request"}, False, id="a-display-label-decides-nothing"),
])
def test_a_refused_request_field_bars_only_a_resend_to_the_route_that_refused_it(usage, barred):
    """#3546: a further send goes to the acting route, so only that route's own received refusal of a request field
    (typed code) makes the summary call another send of the refused request; a configured fallback's refusal, a bare
    400, a size refusal, an unsent attempt or a display label leave the rail to its other causes. A field the wire
    ladder repairs never reaches this row (``test_provider_terminal_notice``'s wire repair)."""
    assert provider_no_call_source(usage, deadline_exhausted=False) == (
        ("same_route_refusal_no_resend", False) if barred else ("", False))


def test_unsent_fallback_does_not_hide_a_comparable_acting_output_refusal():
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY

    acting = {**_FIELD, "llm_call_id": "own", "physical_attempt_id": "attempt", "provider_code": "invalid_value"}
    usage = {"_acting_route_failure": dict(acting), FALLBACK_PRESEND_SIZE_KEY: {"failure": dict(acting)}}
    assert provider_no_call_source(usage, False, compare_output_limit=True)[0] == "same_route_refusal_no_resend"
    usage["_acting_route_failure"]["refused_output_limit"] = {
        "attempt_id": "attempt", "field": "max_tokens", "binding": ["route"], "value": 4096}
    assert provider_no_call_source(usage, False, compare_output_limit=False)[0] == "same_route_refusal_no_resend"
    assert provider_no_call_source(usage, False, compare_output_limit=True) == ("", False)


def test_the_owner_row_names_what_happened_once_per_task_and_model():
    notes = []
    usage = {"_model_substitutions": [
        {"requested": "exact-model", "observed": "cheaper-model", "account": "account-a",
         "disposition": "redo"},
        {"requested": "exact-model", "observed": "cheaper-model", "account": "account-b",
         "disposition": "redo"},
    ]}
    for _ in range(2):
        emit_model_substitution(usage, task_id="task-one",
                                emit_progress=lambda text, **meta: notes.append((text, meta)))
    text, meta = notes[0]
    assert len(notes) == 1
    assert "cheaper-model answered instead of the requested exact-model" in text
    assert "Claudexor account account-a" in text
    # The host stops preferring an account; it never claims the round moved.
    assert "asked again without naming an account" in text
    assert "another account" not in text
    assert meta == {"card_row": "timeline", "card_row_id": "task-one:model_substitution:exact-model"}


def test_a_refusal_row_does_not_claim_the_round_was_redone():
    notes = []
    emit_model_substitution(
        {"_model_substitutions": [{"requested": "a", "observed": "b", "account": "",
                                   "disposition": "pinned_account"}]},
        task_id="task-one", emit_progress=lambda text, **meta: notes.append(text))
    assert "the account is pinned, so the round was not asked again" in notes[0]
    assert "Claudexor account" not in notes[0]


def test_dropping_one_source_continuation_keeps_every_other_message_intact():
    messages = [
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "said", "tool_calls": [{"id": "a"}],
         "nativeContinuation": {"route": {"source": "codex"}, "payload": [{"type": "reasoning"}]}},
        {"role": "assistant", "content": "other engine",
         "nativeContinuation": {"route": {"source": "other"}, "payload": []}},
    ]
    original = deepcopy(messages)
    prepared, changed = drop_source_native_messages(messages, source="codex")
    assert messages == original  # the caller's history is never mutated in place
    assert len(changed) == 1 and changed[0]["old_route"] == {"source": "codex"}
    assert "nativeContinuation" not in prepared[1] and prepared[1]["tool_calls"] == [{"id": "a"}]
    assert prepared[1]["content"] == "said" and "nativeContinuation" in prepared[2]
    assert drop_source_native_messages(prepared, source="codex")[1] == []
