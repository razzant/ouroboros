"""Late-result tier and its payer on the real request, closing clock, and remaining-time debit."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from ouroboros import extension_late_result as elr
from ouroboros import usage_accounting as ua
from ouroboros.model_wait import EXECUTION_CLOSE_KEY, execution_close
from ouroboros.owner_continue import recorded_execution_seconds
from tests._api_provider_testing import transport  # noqa: F401 -- the API provider double

HOME, ROUTER = "openai::primary", "openrouter::vendor/model"
REMOTE = "remote:" + "d" * 64


def _ctx(route: dict, ref: str = "r1") -> SimpleNamespace:
    return SimpleNamespace(active_use_local=False, tools=SimpleNamespace(_ctx=SimpleNamespace(
        _late_report_ref=ref, _late_result_route=route, task_metadata={}, task_id="return")))


@pytest.fixture
def paid_call(transport, monkeypatch):  # noqa: F811
    """One settled call on the operator's saved connections: the tier on the wire, its capture, and the route a letter
    reads back after a restart from the row that call's own record wrote."""
    from ouroboros.llm_observability import record_main_response
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.provider_models import PROVIDER_CREDENTIAL_GROUPS
    from tests._task_settings_helpers import save_role_choices

    root, client, sent = transport
    monkeypatch.setattr(client, "_api_key_override", None)  # a one-off key names no saved connection
    for name in (*PROVIDER_CREDENTIAL_GROUPS["openai"], *PROVIDER_CREDENTIAL_GROUPS["openrouter"],
                 "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    (root / "settings.json").write_text("{}", encoding="utf-8")
    save_role_choices({}, OUROBOROS_MODEL=HOME, OUROBOROS_MODEL_LIGHT="", OUROBOROS_MODEL_SAFETY="",
                      OUROBOROS_MODEL_PROCESSING_PREFERENCES={"main": "standard"},
                      OPENAI_API_KEY="synthetic-openai", OPENROUTER_API_KEY="synthetic-router")
    measured = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "example-round", None, None, False, False)

    def call(model, **options):
        sent.clear()
        with ua.bind_physical_attempt_context(measured):
            message, usage = client.chat([{"role": "user", "content": "go on"}], model, **options)
        [request] = sent
        assert "processing_connection" not in request
        capture, record = ua.last_physical_attempt_capture(), {}
        assert capture.state == "settled"
        record_main_response(root, task_id="processing", llm_call_id="example", msg=message, usage=usage,
                             accumulated_usage=record, call_ids={}, model=model, display_model=model,
                             provider=capture.provider, use_local=False, request_ref={}, physical=capture, host_route={},
                             model_account_override=None, persist=lambda *_args, **_kwargs: {})
        route = elr._captured_route(SimpleNamespace(_current_llm_call_meta=record["_last_llm_call_meta"]))
        return request.get("payload", request).get("service_tier"), capture, json.loads(json.dumps(route))

    return call


@pytest.fixture
def admits(tmp_path, monkeypatch):
    """The last check before a returning letter's physical send, its source, room and clock granted: ``request`` alone
    decides. A yes writes the letter's one send claim, a no leaves the letter unclaimed."""
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: tmp_path)
    monkeypatch.setattr("supervisor.message_ingress.accepted_chat_message", lambda *_args, **_kw: {"late_report_sha256": "x"})
    monkeypatch.setattr("ouroboros.dialogue_provenance.agent_note_text", lambda _row: "The example answer.")
    monkeypatch.setattr(elr, "current_source", lambda *_args, **_kw: ("", {"source": {}}))
    monkeypatch.setattr(elr, "return_turn_metadata", lambda *_args, **_kw: {})

    def admit(route, request):
        ref = "late-result-" + uuid.uuid4().hex * 2
        path = elr._binding_path(tmp_path, ref)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": elr.VERSION, "chat_id": 1, "root_task_id": "source", "route": route}),
                        encoding="utf-8")
        ctx = _ctx(route, ref)
        yes = elr.LetterSend(ctx, tmp_path, ref, route).admit(
            request, {"messages": [{"role": "user", "content": "The example answer."}]}, SimpleNamespace(attempt_id="example"))
        assert yes is ("send_claim" in elr.binding_for_report(tmp_path, ref))
        assert yes is elr.return_candidate(ctx, None)(request)  # the first attempt's own check answers the same
        return yes

    return admit


@pytest.mark.parametrize("field", ["OPENAI_PROJECT_ID", "OPENAI_ORG_ID"])
def test_a_returned_letter_asks_fast_only_of_the_project_its_settled_call_paid(paid_call, admits, monkeypatch, field):
    """A saved connection's revision survives a restart under another OpenAI project; the acceleration must not."""
    monkeypatch.setenv(field, "synthetic-account-A")
    bought, settled, route = paid_call(HOME, processing_preference="fast")
    payer = route["processing_account"]
    assert bought == "priority" and payer.startswith("api:openai#") and payer != route["dispatch_account"]
    assert not any(secret in json.dumps(route) for secret in ("synthetic-account", "synthetic-openai"))
    assert "processing_account" not in asdict(settled.physical_context)  # private: no ledger row or receipt holds it
    options = elr.return_processing_options(_ctx(route))
    assert options == {"processing_preference": "fast", "processing_connection": (payer, "")}

    tier, same, _ = paid_call(HOME, **options)
    assert tier == bought and admits(route, same)
    assert not admits(route, replace(same, processing_preference=""))  # its own payer is still asked for its own tier

    monkeypatch.setenv(field, "synthetic-account-B")
    tier, moved, _ = paid_call(HOME, **options)
    assert tier is None and moved.physical_context.dispatch_account == route["dispatch_account"]
    assert admits(route, moved)  # the letter is still read, at the Default
    tier, raw, _ = paid_call(HOME, processing_preference="fast")  # what a return sent before it named its payer
    assert tier == bought and not admits(route, raw)

    # A letter written before the witness: its connection matches, its project is unknown, so nothing is accelerated.
    older = {key: value for key, value in route.items() if key != "processing_account"}
    assert elr.return_processing_options(_ctx(older)) == {"processing_preference": ""}
    assert admits(older, moved) and not admits(older, raw) and not admits(older, same)


@pytest.mark.parametrize("tier", ["", "standard", "economy"])
def test_an_ordinary_tier_returns_unchanged_and_a_changed_connection_still_gets_nothing(paid_call, admits, monkeypatch, tier):
    from tests._task_settings_helpers import save_role_choices

    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-account-A")
    asked, _, route = paid_call(HOME, processing_preference=tier)
    assert route["processing_preference"] == tier and "processing_account" not in route
    options = elr.return_processing_options(_ctx(route))
    assert options == {"processing_preference": tier}
    _, _, fast = paid_call(HOME, processing_preference="fast")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-account-B")
    again, moved, _ = paid_call(HOME, **options)
    assert again == asked and admits(route, moved)

    save_role_choices({}, OPENAI_API_KEY="synthetic-replacement")
    _, replaced, _ = paid_call(HOME, **options)
    assert replaced.physical_context.dispatch_account not in ("", route["dispatch_account"])
    assert not admits(route, replaced)  # another recipient: the letter stays in its room at any tier
    withheld, replaced, _ = paid_call(HOME, **elr.return_processing_options(_ctx(fast)))
    assert withheld is None and not admits(fast, replaced)


def test_an_older_letter_of_a_connection_with_one_payer_keeps_its_fast(paid_call, admits):
    bought, _, route = paid_call(ROUTER, processing_preference="fast")
    assert bought and route.pop("processing_account") == route["dispatch_account"]
    tier, same, _ = paid_call(ROUTER, **elr.return_processing_options(_ctx(route)))
    assert tier == bought and admits(route, same)


@pytest.mark.parametrize("model,account,saved,tier,expected", [
    ("claudexor::codex=example", "pin:one", None, "fast", {"processing_preference": "fast"}),  # its profile is its payer
    ("claudexor@studio::codex=example", "pin:one", None, "fast", {"processing_preference": ""}),  # which engine is unknown
    ("claudexor@studio::codex=example", "pin:one", REMOTE, "fast",
     {"processing_preference": "fast", "processing_connection": (REMOTE, "")}),
    ("claudexor@studio::codex=example", "pin:one", None, "economy", {"processing_preference": "economy"}),
    ("openai@work::example", "api:openai@work#" + "a" * 32, None, "ultrafast", {"processing_preference": ""}),
])
def test_an_acceleration_without_a_proven_payer_returns_at_the_default(model, account, saved, tier, expected):
    from ouroboros.model_slots import processing_on_target
    from ouroboros.provider_connections import processing_account, returned_tier

    provider = "claudexor" if model.startswith("claudexor") else "openai"
    route = {"model": model, "provider": provider, "physical_model": "example", "dispatch_account": account,
             "use_local": False, "processing_preference": tier, **({"processing_account": saved} if saved else {})}
    assert elr.return_processing_options(_ctx(route)) == expected
    # The resolved target names the payer the last check compares; a remote engine's is what its gateway verifies.
    target = {"provider": provider, "connection": "studio" if "@studio" in model else ""}
    sent = processing_on_target(target, expected["processing_preference"], expected.get("processing_connection"),
                                host_target=target)
    context = SimpleNamespace(processing_account=processing_account(target))
    assert sent == returned_tier(route, tier, context) == expected["processing_preference"]
    assert context.processing_account == (saved or "")


@pytest.mark.parametrize("engine,payer", [("", ""), ("@studio", REMOTE)])
@pytest.mark.parametrize("asked,tier,returned", [
    ("auto", "ultrafast", ""),  # agreed for Auto: the profile that happened to serve is another choice
    ("pin:one", "ultrafast", "ultrafast"),
    ("auto", "fast", "fast"),  # Fast is agreed for the payment source, whichever of its profiles serves
    ("pin:one", "fast", "fast"),
    ("auto", "economy", "economy"),
])
def test_a_return_pinned_to_the_serving_profile_keeps_ultrafast_only_from_a_call_pinned_there(
        admits, engine, payer, asked, tier, returned):
    model = f"claudexor{engine}::codex=example"
    call = {"model": model, "physical_provider": "claudexor", "physical_model": model, "dispatch_account": asked,
            "use_local": False, "processing_preference": tier,
            "observed_route": {"source": "codex", "model": "example", "credentialProfileId": "one"},
            **({"processing_account": payer} if payer and tier != "economy" else {})}
    route = json.loads(json.dumps(elr._captured_route(SimpleNamespace(_current_llm_call_meta=call))))
    # The letter still names what its call asked for and who served it: a live round compares exactly these.
    assert (route["dispatch_account"], route["credential_profile_id"], route["processing_preference"]) == ("pin:one", "one", tier)

    def options(saved, sent):
        account = {"processing_connection": (payer, "")} if payer and sent in ("fast", "ultrafast") else {}
        assert elr.return_processing_options(_ctx(saved)) == {"processing_preference": sent, **account}
        assert elr.return_processing_preference(_ctx(saved)) == sent  # the same tier its admission prices
        assert elr.return_account(_ctx(saved), None) == "one"

    def request(sent, account="pin:one"):
        return SimpleNamespace(provider="claudexor", model=model, processing_preference=sent, candidate_raw_sha256="0" * 64,
                               physical_context=SimpleNamespace(dispatch_account=account, processing_account=payer))

    options(route, returned)
    assert admits(route, request(returned))  # the letter is read by the same recipient
    assert not admits(route, request(returned, "pin:two")) and not admits(route, request(returned, "auto"))
    if tier != returned:
        assert not admits(route, request(tier))

    # A letter written before this fact was recorded cannot tell Auto from a pin: only its Ultrafast is withheld.
    older = {key: value for key, value in route.items() if key != "account_pinned"}
    options(older, "" if tier == "ultrafast" else tier)
    assert admits(older, request("" if tier == "ultrafast" else tier))
    if tier == "ultrafast":
        assert not admits(older, request(tier))


def test_processing_preference_economy_and_default_vs_unknown():
    base = {"model": "openai::gpt-5", "physical_provider": "openai", "physical_model": "openai/gpt-5",
            "dispatch_account": "conn:openai", "use_local": False}
    econ = elr._captured_route(SimpleNamespace(_current_llm_call_meta={**base, "processing_preference": "economy"}))
    default = elr._captured_route(SimpleNamespace(_current_llm_call_meta={**base, "processing_preference": ""}))
    assert econ["processing_preference"] == "economy" and "submitted_processing_mode" not in econ
    assert default["processing_preference"] == "" and "submitted_processing_mode" not in default
    assert elr._captured_route(SimpleNamespace(_current_llm_call_meta=dict(base))) == {}
    assert elr._captured_route(SimpleNamespace(_current_llm_call_meta={**base, "processing_preference": "default"})) == {}
    assert elr.return_processing_preference(_ctx(econ), default="fast") == "economy"
    assert elr.return_processing_preference(_ctx(default), default="fast") == ""
    for bad in (dict(base), {**base, "processing_preference": "default"}):
        with pytest.raises(elr.LateResultUnavailable):
            elr.return_processing_preference(_ctx(bad), default="fast")


def test_execution_close_direct_first_turn_vs_other_attempts():
    first = {"id": "t1", "_is_direct_chat": True, "execution_timeout_sec": 60, "_execution_owner": {"task_id": "t1", "kind": "direct", "task_attempt": 0}}
    closed = execution_close(first, {"attempt": 1, "started_at": 100.0, "task": first}, now=112.5)
    assert closed == {EXECUTION_CLOSE_KEY: {"sec": 12.5, "attempt": 0}}
    assert recorded_execution_seconds({"task_id": "t1", "task_attempt": 0, **closed}) == pytest.approx(12.5)
    assert recorded_execution_seconds({"task_id": "t1", "task_attempt": 1, **closed}) is None
    retry = {"id": "t2", "_is_direct_chat": True, "_attempt": 2, "execution_timeout_sec": 60, "_execution_owner": {"task_id": "t2", "kind": "direct", "task_attempt": 2}}
    assert execution_close(retry, {"attempt": 2, "started_at": 10.0}, now=15.0) == {EXECUTION_CLOSE_KEY: {"sec": 5.0, "attempt": 2}}
    assert execution_close({"id": "p1", "execution_timeout_sec": 60}, {"attempt": 1, "started_at": 20.0}, now=27.0) == {EXECUTION_CLOSE_KEY: {"sec": 7.0, "attempt": 1}}


def test_debit_return_execution_no_fresh_seconds_on_unknown():
    source = {"task_id": "src-1", "status": "completed", elr._SHARED_EXECUTION: {
        "spent": {"src-1": 5.0}, "active": {"task_id": "ret-1", "report_ref": "r1", "scopes": ["src-1"], "seconds": 35.0}}}
    settled = {"task_id": "ret-1", "status": "completed", "task_attempt": 0, "admission_author": {"late_report_ref": "r1"}}
    spent, left = elr.debit_return_execution(source, {"src-1": 40.0}, {**settled, EXECUTION_CLOSE_KEY: {"sec": 12.5, "attempt": 0}})
    assert spent == {"src-1": pytest.approx(17.5)} and left == pytest.approx(22.5)
    with pytest.raises(elr.LateResultUnavailable):
        elr.debit_return_execution(source, {"src-1": 40.0}, settled)
    with pytest.raises(elr.LateResultUnavailable):
        elr.debit_return_execution(source, {"src-1": 40.0}, {**settled, EXECUTION_CLOSE_KEY: {"sec": 35.0, "attempt": 0}})
