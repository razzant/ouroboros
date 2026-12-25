"""Account credits across the model loop, passive waits, and own wakes.

The fake engine answers Claudexor wire requests. It cannot perform inference.
The production client owns fallback, wait, approval, and scope decisions.
"""

import json
import os
import queue
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from ouroboros import (
    claudexor_daemon,
    consciousness,
    consciousness_allowance,
    context,
    context_fit,
    install_identity,
    llm_capability_policy,
    llm_claudexor,
    model_wait,
    subagent_runtime,
    usage_store,
)
from ouroboros import usage_accounting as money
from ouroboros.density_identity import target_scope
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
from ouroboros.llm_claudexor import ClaudexorModelError
from ouroboros.llm_routing import resolve_target
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, task_model_binding
from ouroboros.settings_integrity import task_settings_snapshot
from ouroboros.task_results import write_task_result
from ouroboros.transport_custody import lost_answer_words
from ouroboros.utils import utc_now_iso
from tests._agent_entry_helpers import task_entry_agent
from tests._native_model_testing import (
    MODEL,
    REF,
    ROUTE,
    ROUTE_B,
    THIRD,
    Gateway,
    _DENIAL,
    _loop_tools,
    _reply,
    _run_denial_loop,
    result,
)
from tests._native_model_testing import (
    live_wait as live_wait,
)
from tests._native_model_testing import (
    main_call as main_call,
)
from tests._native_model_testing import (
    setup as setup,
)
from tests._reference_book_fixtures import _core
from tests._usage_store_testing import attempt_rows_in_start_order
from tests.fixtures_usage_store import _settle
from tests.test_consciousness import clock as clock

SPARE = "claudexor::codex=spare-model"
REVISION = "revision-account-a-enabled"
PAYER = "payer-account-a"
CATALOG_WINDOW = 387_000
CATALOG_OUTPUT = 32_768
CREDIT_OPERATIONS = [
    {"id": "get:account-credits", "method": "GET", "path": "/v2/account-credits"},
    {"id": "patch:account-credits", "method": "PATCH", "path": "/v2/account-credits"},
    {"id": "get:model-sources.id.models", "method": "GET", "path": "/v2/model-sources/:id/models",
     "parameters": [{"name": "includeAdmission", "location": "query", "enum": ["true"]},
                    {"name": "creditClient", "location": "query", "type": "string"}]},
]


class CreditWire:
    """Synthetic control-route replies plus the existing upload/result double.

    Use the real create and catalog serializers, so assertions see the actual
    JSON request object, query keys, and number of idempotency keys on the wire.
    """

    def __init__(self, monkeypatch, gateway: Gateway, *, max_posts):
        self.gateway = gateway
        self.max_posts = max_posts
        self.enabled = True
        self.credits_usable = True
        self.subscription_available = False
        self.primary_problem = None  # optional sent refusal from the engine
        self.create_keys = []
        self.posts = []
        self.admissions = {}
        self.detail_reads = []
        self.catalogs = []
        self.credit_reads = []
        self.credit_models = []
        self.observed_at = utc_now_iso()
        self.complete = gateway.create_model_operation
        gateway.operation_catalog = CREDIT_OPERATIONS
        engine = object.__new__(ClaudexorGateway)
        monkeypatch.setattr(engine, "_request", self.request)
        monkeypatch.setattr(gateway, "_request", self.request, raising=False)
        for name in ("list_model_sources", "list_source_models", "create_model_operation", "get_model_operation"):
            monkeypatch.setattr(gateway, name, getattr(engine, name), raising=False)
        for owner in (llm_capability_policy, llm_claudexor, claudexor_daemon):
            monkeypatch.setattr(owner, "read_owned_gateway", lambda **_kw: gateway)
        monkeypatch.setattr(llm_claudexor, "model_gateway", lambda factory: factory())

    def request(self, method, path, *, json_body=None, headers=None, **_kw):
        url = urlsplit(path)
        params = {k: v[0] for k, v in parse_qs(url.query).items()}
        if (method, url.path) == ("GET", "/v2/account-credits"):
            client = params["client"]
            self.credit_reads.append(client)
            self.credit_models.append(params.get("model"))
            reason = ("disabled" if not self.enabled else "subscription_available" if self.subscription_available
                      else "balance_unavailable" if not self.credits_usable else None)
            return {"client": client, "accounts": [{
                "harnessId": "codex", "profileId": "account-a", "mode": "native_credits", "payerId": PAYER,
                "payerLabel": "Synthetic payer", "enabled": self.enabled, "revision": REVISION if self.enabled else "off",
                "eligible": reason is None,
                "reason": reason,
            }]}
        if (method, url.path) == ("GET", "/v2/model-sources"):
            return {"sources": [{"id": "codex", "credentialHarness": "codex"}]}
        if (method, url.path) == ("GET", "/v2/model-sources/codex/models"):
            return self.catalog(params)
        if (method, url.path) == ("POST", "/v2/model-operations"):
            return self.create(json_body, headers)
        if method == "GET" and url.path.startswith("/v2/model-operations/op-"):
            operation_id = url.path.rsplit("/", 1)[-1]
            self.detail_reads.append(operation_id)
            return self.operation_detail(self.gateway.detail(int(operation_id.removeprefix("op-"))), headers)
        pytest.fail(f"Unexpected control operation: {method} {path}")

    def catalog(self, params):
        self.catalogs.append(params)
        model = params.get("requestedModel", ROUTE["model"])
        permitted = self.enabled and self.credits_usable and params.get("creditClient") in self.credit_reads
        if model == ROUTE["model"] and not (self.subscription_available or permitted):
            raise ClaudexorUnavailable("subscription_window_exhausted", "Included usage is exhausted", status_code=429)
        route = ROUTE if model == ROUTE["model"] else ROUTE_B
        return {"source": "codex", "credentialProfileId": route["credentialProfileId"],
                "accountFingerprint": route["accountFingerprint"], "observedAt": self.observed_at,
                "provenance": "provider_http", "admission": {"requestedModel": model, "inventoryAbsence": "authoritative"},
                "models": [{"id": model, "contextWindow": CATALOG_WINDOW, "maxOutputTokens": CATALOG_OUTPUT}]}

    def create(self, body, headers):
        key = headers["Idempotency-Key"]
        self.create_keys.append(key)  # count attempts the synthetic guard below rejects, too
        assert len(self.posts) < self.max_posts, "Unexpected repeat or fallback generation"
        assert body["request"] == REF
        payload = self.gateway.uploads[-1][0]
        model = payload["model"]
        assert "creditApproval" not in payload, "Approval belongs to create, not the uploaded model payload"
        assert not any(prior_key == key for _, _, prior_key in self.posts)
        self.posts.append((model, deepcopy(body), key))
        primary = model == ROUTE["model"]
        approval = body.get("creditApproval") or {}
        paid = (primary and not self.subscription_available and self.enabled and self.credits_usable
                and approval.get("client") in self.credit_reads and approval.get("revisions") == [REVISION])
        answered = not primary or self.subscription_available or paid
        account = payload["account"].get("profileId")
        route = {**(ROUTE_B if account == "account-b" or not primary else ROUTE), "model": model}
        declined = primary and self.primary_problem is not None
        if declined:
            reply = result(outcome="failed", route=route, problem=deepcopy(self.primary_problem))
            reply["message"] = None
        elif answered:
            text = "Primary answered" if primary else "Configured spare answered"
            reply = _reply(route, {"role": "assistant", "content": text})
        else:
            problem = {"code": "subscription_window_exhausted", "message": "Included usage is exhausted",
                       "context": {"resetsAt": "2099-01-01T00:00:00Z", "generationStarted": False}}
            reply = result(outcome="failed", route=route, problem=problem)
            reply.update(message=None, usage=dict.fromkeys(reply["usage"]))
        self.gateway.results.append(reply)
        self.gateway.dispatch.append("response_received" if answered or declined else "not_started")
        if paid:
            self.admissions[f"op-{len(self.posts) - 1}"] = {"client": approval["client"], "harnessId": "codex",
                                                           "profileId": "account-a", "payerId": PAYER}
        detail = self.complete(REF, idempotency_key=key)
        return self.operation_detail(detail, headers)

    def operation_detail(self, detail, headers):
        if admission := self.admissions.get(detail["id"]):
            assert (headers or {}).get("X-Claudexor-Account-Credits") == "1"
            detail["dispatch"]["creditAdmission"] = admission
        return detail


def _wire(monkeypatch, root, gateway, *, max_posts):
    def no_http(*_args, **_kwargs):
        pytest.fail("This flow must use the in-process engine fixture")

    for transport in (httpx.Client, httpx.AsyncClient):
        monkeypatch.setattr(transport, "send", no_http)
    with install_identity.acting_as(root):
        install_identity.initialize_install()
    gateway.results = []
    gateway.dispatch = []
    return CreditWire(monkeypatch, gateway, max_posts=max_posts)


def _approval(wire):
    # Use the identifier the app actually negotiated. No patched grant builder.
    assert wire.credit_reads
    client = wire.credit_reads[0]
    assert client.startswith("ouroboros-") and len(client) == 42
    assert all(item == client for item in wire.credit_reads)
    return {"client": client, "revisions": [REVISION]}


@pytest.mark.parametrize("margin_only", [False, True])
def test_worker_start_sizes_credit_route_using_the_loops_explicit_ceiling(setup, monkeypatch, margin_only):
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.loop import _resolve_task_cost_ceiling
    from ouroboros.task_pacing import COST_PLANNING_MARGIN_USD

    root, gateway, _ = setup
    wire = _wire(monkeypatch, root, gateway, max_posts=0)
    usage_store.migrate_from_journal(root)
    repo = root.parent / "repo"
    repo.mkdir()
    worker = OuroborosAgent(Env(repo_dir=repo, drive_root=root))
    core = _core(root, memory=False, arch_words=0, book_tokens=0)
    monkeypatch.setattr(context, "_capture_context_core", lambda *_a, **_kw: core)
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    task = {"id": "task-one", "type": "task", "_attempt": 1, "chat_id": 1, "text": "Check the fit",
            "model": MODEL, "use_local_model": False, "model_role": "main",
            "credential_profile_id": ROUTE["credentialProfileId"], "budget_drive_root": str(root),
            "task_contract": {"budget_profile": {"cost_hard_stop_pct": 50}}}
    scope = replace(money.current_usage_scope(), root_limit_usd=COST_PLANNING_MARGIN_USD + (0 if margin_only else 1))
    with money.usage_scope(scope), model_wait.task_model_wait_scope(
        task=task, drive_root=root, event_queue=None, worker_slot_held=False
    ):
        ctx, _, caps = worker._prepare_task_context(task)
        assert _resolve_task_cost_ceiling(ctx, caps["budget_remaining"]) is ctx._cost_ceiling

    assert wire.catalogs and not gateway.uploads and not wire.posts and not attempt_rows_in_start_order(root)
    if margin_only:
        assert all("creditClient" not in row for row in wire.catalogs)
        assert ctx._cost_ceiling.state == "exhausted_soft_land"
    else:
        # The first query must work; a retry after rendering the Runtime block is too late for start-bound admission.
        assert wire.catalogs[0].get("creditClient") == _approval(wire)["client"]
        assert caps["context_fit"]["window_tokens"] == CATALOG_WINDOW and ctx._cost_ceiling.ceiling_usd == 1.0


@pytest.mark.parametrize("case", ["cold", "cached-refusal", "disabled", "budget-closed", "other-pin", "old-engine"])
def test_context_fit_reads_exact_credit_catalog_before_text_send(setup, monkeypatch, case):
    root, gateway, client = setup
    wire = _wire(monkeypatch, root, gateway, max_posts=1)
    usage_store.migrate_from_journal(root)  # boot prepares the ledger; never seed model capacity or spend
    model = ROUTE["model"]
    pin = "account-b" if case == "other-pin" else ROUTE["credentialProfileId"]
    task = {"id": "task-one", "type": "task", "model": MODEL, "use_local_model": False,
            "model_role": "main", "credential_profile_id": pin}
    # A cold sizing call has no live loop ceiling yet. The worker has admitted its payer.
    write_task_result(root, task["id"], "running", root_task_id=task["id"])
    query = {"credentialProfileId": pin, "requestedModel": model, "includeAdmission": "true"}
    wire.enabled = case not in {"disabled", "cached-refusal"}
    if case == "old-engine":
        # Exact catalog admission preceded credits; absence of the credits operations leaves its old query alone.
        exact_catalog = CREDIT_OPERATIONS[-1]
        gateway.operation_catalog = [{**exact_catalog, "parameters": exact_catalog["parameters"][:1]}]
    if case == "cached-refusal":
        _, denied = context._context_fit_route(task, allow_fetch=True)
        assert (denied.status, denied.read, denied.window_tokens) == ("failed", "failed", 0)
        wire.enabled = True
        _, cached = context._context_fit_route(task, allow_fetch=False)
        assert (cached.status, cached.read, cached.window_tokens) == ("failed", "", 0)
        assert wire.catalogs == [query]
    scope = money.current_usage_scope()
    if case == "budget-closed":
        scope = replace(scope, global_limit_usd=0.0)
    prior_catalogs = len(wire.catalogs)

    with money.usage_scope(scope):
        plan = context_fit.build_context_fit_plan(
            SimpleNamespace(drive_root=root), _core(root, memory=False, arch_words=0, book_tokens=0), task,
            preferred_mode="max", tool_schemas=[], route_resolver=context_fit.RouteQuestion(task))

    assert not gateway.uploads and not wire.posts and not attempt_rows_in_start_order(root)
    catalogs = wire.catalogs[prior_catalogs:]
    if case not in {"cold", "cached-refusal"}:
        assert catalogs and all(row == query for row in catalogs)
        assert plan.status == "failed" and not plan.window_witness_bound
        assert wire.credit_models == ([] if case == "old-engine" else [model] * len(catalogs))
        return

    # Only the exact credited catalog states these capacities. A cached no-consent refusal
    # must not mask the later eligible read: the ordinary fit asks again with route_read_again.
    approval = _approval(wire)
    assert catalogs == [{**query, "creditClient": approval["client"]}]
    assert wire.credit_models == [model] * (2 if case == "cached-refusal" else 1)
    assert plan.account_pin == pin and plan.model_route == ROUTE and plan.window_witness_bound
    assert (plan.window_tokens, plan.output_reserve_tokens) == (CATALOG_WINDOW, CATALOG_OUTPUT)
    assert plan.window_evidence == ("live", wire.observed_at)

    answer, _ = client.chat(plan.messages_for(plan.initial_mode), plan.model, max_tokens=plan.output_reserve_tokens,
                            model_role=plan.model_role, model_account_override=plan.account_pin, wait_for_resources=False)
    assert answer["content"] == "Primary answered"
    [(sent_model, body, _)] = wire.posts
    assert sent_model == model and body["creditApproval"] == approval
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": pin}
    assert wire.credit_models[-1] == model and len(wire.credit_models) == (3 if case == "cached-refusal" else 2)
    # The same returned answer witnesses its tokenizer and the credit selection, not a price.
    tokenizer = target_scope(resolve_target(plan.model))
    capture = money.last_physical_attempt_capture()
    (row,) = attempt_rows_in_start_order(root)
    assert tokenizer and capture.density_scope == tokenizer and capture.attempt_id == row["attempt_id"]
    assert (row["state"], row["credit_operation_id"], row["credit_admissions"], row["cost_usd"]) == (
        "settled", "op-0", [wire.admissions["op-0"]], None,
    )


@pytest.mark.parametrize("case", [
    "cold-pin", "cached-quota-refusal", "cached-quota-refusal-default", "cached-quota-refusal-remote", "disabled-unknown",
])
def test_plan_packet_sizes_an_eligible_credited_pin_once(setup, monkeypatch, case):
    from ouroboros import capability_evidence, remote_engines
    from ouroboros.llm_routing import resolve_target
    from ouroboros.review_records import ReviewSlot
    from ouroboros.reviewer_window import resolve_reviewer_window
    from ouroboros.tools import plan_packet
    from ouroboros.tools.plan_dialogue import dialogue_slot_inputs, render_dialogue
    from ouroboros.tools.plan_review_runtime import plan_fanout_inputs
    from tests._review_substrate_shared import user_text

    root, gateway, _ = setup
    wire = _wire(monkeypatch, root, gateway, max_posts=0)
    usage_store.migrate_from_journal(root)
    write_task_result(root, "task-one", "running", root_task_id="task-one")
    remote = case == "cached-quota-refusal-remote"
    model = MODEL.replace("::", "@vps::", 1) if remote else (
        MODEL.replace("::", "@default::", 1) if case == "cached-quota-refusal-default" else MODEL)
    remote_reads = []
    if remote:
        monkeypatch.setattr(remote_engines, "engine_connection_rows",
                            lambda settings=None: [{"name": "vps", "ssh_host": "synthetic", "enabled": True}])

        def remote_gateway(engine, *, timeout_sec=None):
            remote_reads.append(engine)
            return gateway

        monkeypatch.setattr(remote_engines, "gateway", remote_gateway)
        monkeypatch.setattr(llm_capability_policy, "read_owned_gateway",
                            lambda **_: pytest.fail("A named remote catalog must not consult the owned engine"))
    pin = ROUTE["credentialProfileId"]
    query = {"credentialProfileId": pin, "requestedModel": ROUTE["model"], "includeAdmission": "true"}
    warm = case.startswith("cached-quota-refusal")
    wire.enabled = case != "disabled-unknown"
    if warm:
        endpoint = resolve_target(model)["capability_route"]["base_url"]
        plain = capability_evidence.probe(root, model=model, provider="claudexor",
            base_url=endpoint, options=capability_evidence.model_account_options(model, credential_profile_id=pin))
        assert plain.status == "failed" and plain.window_tokens == 0
        assert wire.catalogs == [query] and not wire.credit_reads
    passive = resolve_reviewer_window(model, credential_profile_id=pin, allow_fetch=False)
    assert passive.window_tokens == 0 and wire.catalogs == ([query] if warm else []) and not wire.credit_reads
    if remote:
        # The fresh refusal is reused; credits cannot lift it on a named remote engine.
        resolved = resolve_reviewer_window(model, credential_profile_id=pin)
        assert resolved.status == "failed" and resolved.window_tokens == 0
        assert remote_reads == ["vps"] and wire.catalogs == [query] and not wire.credit_reads
        assert not gateway.uploads and not wire.posts and not attempt_rows_in_start_order(root)
        return

    slot = ReviewSlot("packet", model, session_profile=pin)
    rows = [dict(stream="chat", direction="in", author="synthetic", text=f"Row {i}: " + "abcdef " * 40_000)
            for i in range(5)]
    own = {"locator": "chat:synthetic", "lines": 1 + len(rows), "text": "snapshot\n" + "\n".join(map(json.dumps, rows))}
    manifest = {"own_dialogue": own}
    dialogue, snapshot = render_dialogue(manifest)
    # Council fitting only replaces the two sections at their original assembly offsets.
    packet, seams = plan_packet.participant_layout(
        objective="Check the pinned route", owner_words="", dialogue_section=dialogue, snapshot_section=snapshot,
        revision=None, delta=None, cross_talk="", own_objections=[], message="", evidence_section="", first_time=True)
    delivery = dialogue_slot_inputs([slot], system_prompt="governance", user_content=packet, session_task="",
        manifest=manifest, slot_messages={}, native_mandatory_chars=0, output_contract="Answer the plan", seams=seams)
    size = delivery["slot_prompt_chars"][slot.slot_id]
    coverage = delivery["dialogue_delivery"][slot.slot_id]
    sent = user_text(delivery["slot_messages"][slot.slot_id][-1]["content"])
    inline = coverage["conversation_inline_rows"]
    assert coverage["conversation_rows"] == len(rows)
    assert [i for i in range(len(rows)) if f"Row {i}:" in sent] == list(range(len(rows) - inline, len(rows)))
    if case == "disabled-unknown":
        assert inline == len(rows) and "exact omitted prefix" not in sent
        assert wire.catalogs == [query] and wire.credit_models == [ROUTE["model"]]
        assert not gateway.uploads and not wire.posts and not attempt_rows_in_start_order(root)
        return
    assert 0 < inline < len(rows) and 0 < size < len(packet)
    assert f"exact omitted prefix: `chat:synthetic::lines=2-{1 + len(rows) - inline}`" in sent
    fit = plan_fanout_inputs([slot], prompt_chars=len(packet), slot_prompt_chars=delivery["slot_prompt_chars"],
                             packet_sizing=delivery["packet_sizing"])
    assert fit["callable_slots"] == [slot] and fit["oversize_rows"] == []
    # Same cap still refuses an irreducible packet; reading twice cannot mask a changed payload.
    refused = plan_fanout_inputs([slot], prompt_chars=len(packet), packet_sizing=delivery["packet_sizing"])
    assert not refused["callable_slots"] and refused["oversize_rows"][0]["operation_state"] == "not_dispatched"
    approval = _approval(wire)
    assert wire.catalogs == ([query] if warm else []) + [{**query, "creditClient": approval["client"]}]
    assert wire.credit_models == [ROUTE["model"]]
    assert not gateway.uploads and not wire.posts and not attempt_rows_in_start_order(root)


def _main_tools(monkeypatch, ctx, owner):
    for key, value in {
        "OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACKS": SPARE, "OUROBOROS_CONTEXT_MODE": "max",
        "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false",
        "OUROBOROS_MAX_ROUNDS": "4", MODEL_ACCOUNTS_KEY: json.dumps({"fallback": ["account-b"]}),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    tools = _loop_tools(ctx, owner)
    tools._ctx.is_direct_chat = True
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    monkeypatch.setattr(owner, "wait", lambda *_a, **_kw: pytest.fail("Unexpected owner wait after model dispatch"))
    return tools


@pytest.mark.parametrize("enabled", [True, False], ids=["credits-before-fallback", "disabled-uses-fallback"])
def test_model_loop_orders_primary_credits_before_configured_fallback(main_call, monkeypatch, enabled):
    ctx, gateway, owner, events, _, _ = main_call
    wire = _wire(monkeypatch, ctx.drive_root, gateway, max_posts=1 if enabled else 2)
    wire.enabled = enabled
    tools = _main_tools(monkeypatch, ctx, owner)

    answer, _, _ = _run_denial_loop(ctx, tools, events)

    assert answer == ("Primary answered" if enabled else "Configured spare answered")
    if enabled:
        [(model, body, _)] = wire.posts
        assert model == ROUTE["model"] and body["creditApproval"] == _approval(wire)
        assert [row["state"] for row in attempt_rows_in_start_order(ctx.drive_root)] == ["settled"]
    else:
        assert [model for model, _, _ in wire.posts] == [ROUTE["model"], "spare-model"]
        assert all("creditApproval" not in body for _, body, _ in wire.posts)
        assert [row["state"] for row in attempt_rows_in_start_order(ctx.drive_root)] == ["released", "settled"]


@pytest.mark.parametrize("path", ["primary", "fallback-after-quota", "fallback-after-sent-denial"])
def test_frozen_credit_veto_ends_the_round_without_another_dispatch(main_call, monkeypatch, path):
    """Use the real payer ledger and production create serialization. A late charge consumes the producer allowance
    after approval is frozen. The live strict claim leaves no included-only repair or route walk after that veto.
    A sent denial before it stays in the terminal's history without replacing the reason shown to the owner."""
    from ouroboros import loop_model_call, loop_round_limits
    from ouroboros.credit_admission_evidence import HOST_REFUSAL
    from ouroboros.loop_llm_call import CODEX_CONTENT_POLICY_DENIED, HOST_DISPATCH_WITHHELD, call_llm_with_retry
    from ouroboros.task_finalization import prepare_terminal_send_event
    from ouroboros.transport_custody import single_physical_send

    ctx, gateway, owner, events, _, _ = main_call
    root = ctx.drive_root
    prior_posts = int(path != "primary")
    sent_denial = path == "fallback-after-sent-denial"
    wire = _wire(monkeypatch, root, gateway, max_posts=prior_posts)
    tools = _main_tools(monkeypatch, ctx, owner)
    payer = replace(money.current_usage_scope(), root_cost_ceiling_usd=1.0)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({
        "main": "account-b" if prior_posts else "account-a", "fallback": ["account-a", "account-b"]}))
    if sent_denial:
        wire.primary_problem = _DENIAL
        # The denied model cannot be asked again this round, on any account.
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SPARE},{THIRD}")
        ctx.messages[:] = [row for row in ctx.messages if row["role"] not in {"assistant", "tool"}]
    elif prior_posts:
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{MODEL},{SPARE}")
    spend = money.reserve_attempt(money.AttemptRequest(model="priced-fixture", provider="openai", reservation_usd=1.0,
                                                       allow_live_fetch=False))
    money.mark_dispatched(spend)
    persist, frozen, claims = llm_claudexor.update_call_manifest_metadata, [], []

    def late_settle(*args, **kwargs):
        saved = persist(*args, **kwargs)
        if kwargs["metadata"].get("creditApproval"):
            frozen.append(gateway.uploads[-1][1])
            assert len(wire.create_keys) == prior_posts
            money.settle_attempt(spend, cost_usd=1.0, cost_final=True)
        return saved

    def no_reclaim(*_args, **_kwargs):
        pytest.fail("A withheld request cannot start context compression or another model call")

    monkeypatch.setattr(llm_claudexor, "update_call_manifest_metadata", late_settle)
    monkeypatch.setattr(loop_model_call, "_apply_refusal_pass", no_reclaim)
    monkeypatch.setattr(loop_round_limits, "_run_emergency_address_pass", no_reclaim)
    with money.usage_scope(payer), single_physical_send(lambda r: claims.append(r.attempt_id)):
        text, usage, trace = _run_denial_loop(ctx, tools, events)
        # Even a late forced refresh trying a different route in this round uses this send boundary.
        refusal = usage["_last_llm_failure"]
        assert call_llm_with_retry(ctx.llm, ctx.messages, THIRD if sent_denial else SPARE, [], ctx.active_effort, ctx.max_retries,
                                   ctx.drive_logs, ctx.task_id, refusal["round"], events, usage,
                                   model_role="fallback:1") == (None, None)

    [withheld] = frozen
    keys = [key for _payload, key in gateway.uploads]
    assert len(keys) == prior_posts + 1 and keys[-1] == withheld
    assert list(gateway.accepted_operations) == wire.create_keys == keys[:prior_posts]
    assert claims == keys and not gateway.cancels
    if prior_posts:
        assert "creditApproval" not in wire.posts[0][1]
    rows = {row["attempt_id"]: row for row in attempt_rows_in_start_order(root)}
    assert rows[withheld]["state"] == "released" and rows[withheld]["physical_failure"][HOST_REFUSAL] == withheld
    assert not rows[withheld].get("credit_admissions")
    failure = usage["_last_llm_failure"]
    assert failure["physical_attempt_id"] == withheld and failure["failure_code"] == HOST_DISPATCH_WITHHELD
    assert not usage["_last_llm_retry_same_request"] and not usage.get("resource_refusal")
    assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
    if sent_denial:
        assert [payload["model"] for payload, _ in gateway.uploads] == [ROUTE["model"], "spare-model"]
        assert rows[keys[0]]["state"] == "settled"
        assert [row["failure_code"] for row in usage["llm_call_refs"]] == [CODEX_CONTENT_POLICY_DENIED, HOST_DISPATCH_WITHHELD]
        notice = usage["terminal_provider_notice"]
        event = prepare_terminal_send_event(
            root, {"id": ctx.task_id, "chat_id": 1}, text, usage,
            {"chat_id": 1, "text": text, "format": "markdown"}, presence=False, custody_audit={},
        )
        assert (event["role"], event["text"]) == ("system", notice)
        assert event.get("progress_meta", {}).get("notice", {}).get("code") not in {
            "model_content_policy_denial", "provider_server_error"}
        assert usage["terminal_provider_cause"] == "request_not_sent"
        headline, _, earlier = event["text"].partition("This round's failed asks:")
        assert "host withheld the account-credit request before sending it" in headline
        assert "Codex content-policy denial" in earlier and ROUTE["model"] in earlier


def test_forced_credit_veto_retains_live_directive_without_refresh(tmp_path, monkeypatch):
    from ouroboros import loop_forced_finalization
    from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD
    from tests.test_delivery_forced_finalization import _forced_test_context

    directive = "Include the second calibration result too."
    incoming = queue.Queue()
    loop, registry, ctx, _ = _forced_test_context(tmp_path, usage={"execution_id": "credit-veto"}, incoming=incoming)
    prepare = loop_forced_finalization._forced_physical_context
    preparations, asks = [], []

    def observed_prepare(context, messages):
        preparations.append(len(messages))
        return prepare(context, messages)

    def withhold(_llm, _messages, model, *_args, **_kwargs):
        asks.append(model)
        if len(asks) != 1:
            return None, None  # the existing wire fence would reject any second pass
        failure = {"round_id": "credit-veto:round:2", "round": 2, "model": model,
                   "physical_attempt_id": "local-refused-attempt", "provider_not_dispatched": True,
                   "attempt_custody_state": "released", "failure_code": HOST_DISPATCH_WITHHELD}
        ctx.accumulated_usage.update(_last_llm_error_kind=HOST_DISPATCH_WITHHELD, _last_llm_failure=failure,
                                     llm_call_refs=[failure])
        incoming.put(directive)
        return None, None

    monkeypatch.setattr(loop_forced_finalization, "_forced_physical_context", observed_prepare)
    monkeypatch.setattr(loop, "call_llm_with_retry", withhold)
    _, usage, trace = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="Partial result",
                                               reason_code="round_limit")

    assert len(preparations) == len(asks) == 1
    assert len(registry._ctx._owner_directives) == 1 and directive in str(ctx.messages)
    assert "FORCED_OWNER_REFRESH" not in str(ctx.messages)
    assert usage["_last_llm_failure"]["physical_attempt_id"] == "local-refused-attempt"
    assert "host withheld the account-credit request before sending it" in usage["terminal_host_notice"]
    assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"


def test_fallback_credit_veto_restores_prior_unknown_attempt(main_call, monkeypatch):
    """A lost answer, a reachable endpoint, a new attempt refused with a 400, then a fallback the credit rule withholds.
    Two requests left. The round ends on the lost one: still unresolved, counted in the last notice, its cost no number."""
    from ouroboros import loop_llm_call, loop_transport
    from ouroboros.credit_admission_evidence import HOST_REFUSAL
    from ouroboros.store import StoreBusy
    from tests._native_model_testing import _BAD, _LOST
    from tests.test_denial_route_edits import _network_waits

    ctx, gateway, owner, events, _, _ = main_call
    root = ctx.drive_root
    wire = _wire(monkeypatch, root, gateway, max_posts=2)
    tools = _main_tools(monkeypatch, ctx, owner)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{MODEL},{THIRD}")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b", "fallback": ["account-a", "account-b"]}))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a, **_kw: False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda *_a, **_kw: {"kind": "upstream_http", "status_code": 200})
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    complete, transition = wire.complete, money._transition
    outstanding, frozen, release_refusals = [], [], []

    def primary_reply(*args, **kwargs):
        reply, dispatch = (_LOST, _BAD)[len(wire.posts) - 1]
        route = gateway.results[-1]["route"]
        gateway.results[-1] = {**deepcopy(reply), "route": route}
        gateway.dispatch[-1] = dispatch
        return complete(*args, **kwargs)

    spend = money.reserve_attempt(money.AttemptRequest(model="priced-fixture", provider="openai", reservation_usd=1.0,
                                                       allow_live_fetch=False))
    money.mark_dispatched(spend)
    persist = llm_claudexor.update_call_manifest_metadata

    def settle_on_frozen_fallback(*args, **kwargs):
        saved = persist(*args, **kwargs)
        if kwargs["metadata"].get("creditApproval"):
            payload, key = gateway.uploads[-1]
            assert payload["account"]["profileId"] == "account-a" and len(wire.posts) == 2
            frozen.append(key)
            outstanding.append(tools._ctx._accumulated_usage.get("_pending_transport_outcome"))
            money.settle_attempt(spend, cost_usd=1.0, cost_final=True)
        return saved

    def refuse_fallback_release(reservation, state, **kwargs):
        # Without a recorded release of this vetoed attempt, included-only reprepare is unavailable.
        if state == "released" and reservation.attempt_id in frozen:
            release_refusals.append(reservation.attempt_id)
            raise StoreBusy("Synthetic contention writing the fallback release", reason="contention")
        return transition(reservation, state, **kwargs)

    monkeypatch.setattr(wire, "complete", primary_reply)
    monkeypatch.setattr(llm_claudexor, "update_call_manifest_metadata", settle_on_frozen_fallback)
    monkeypatch.setattr(money, "_transition", refuse_fallback_release)
    with money.usage_scope(replace(money.current_usage_scope(), root_cost_ceiling_usd=1.0)):
        _, usage, trace = _run_denial_loop(ctx, tools, events)

    lost, bad, veto = [key for _, key in gateway.uploads]
    assert wire.create_keys == list(gateway.accepted_operations) == [lost, bad]
    assert frozen == release_refusals == [veto]
    assert outstanding == [None]  # the new attempt's grant took the lost one out of custody: only the ending restores it
    assert _network_waits(main_call)[-2:] == [
        ("recovered", "new_attempt_after_unknown_outcome"), ("ended", loop_llm_call.HOST_DISPATCH_WITHHELD)]
    lost_row, bad_row, veto_row = usage["llm_call_refs"]
    assert [(row["physical_attempt_id"], row["failure_code"]) for row in (lost_row, bad_row, veto_row)] == [
        (lost, "provider_outcome_unknown"), (bad, "bad_request"), (veto, loop_llm_call.HOST_DISPATCH_WITHHELD)]
    assert len({row["round_id"] for row in (lost_row, bad_row, veto_row)}) == 1
    assert veto_row["provider_not_dispatched"] is True and not veto_row["operation_id"]
    pending = usage["_pending_transport_outcome"]
    assert (pending["outcome"], pending["physical_attempt_id"], pending["operation_id"]) == ("unknown", lost, "op-0")
    assert pending["attempt_end_known"] is False
    assert pending == usage["transport_recovery"]["previous_attempt"]
    rows = {row["attempt_id"]: row for row in attempt_rows_in_start_order(root)}
    assert rows[lost]["state"] == rows[veto]["state"] == "unresolved" and rows[lost].get("cost_usd") is None
    assert rows[veto]["physical_failure"][HOST_REFUSAL] == veto and not gateway.cancels
    assert usage["terminal_provider_cause"] == "provider_outcome_unknown"
    assert lost_answer_words(1) in usage["terminal_provider_notice"].split("\n", 1)[0]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


def test_model_loop_does_not_repeat_or_fallback_after_lost_credit_create(main_call, monkeypatch):
    ctx, gateway, owner, events, _, _ = main_call
    wire = _wire(monkeypatch, ctx.drive_root, gateway, max_posts=1)
    gateway.lose_create = True  # the engine accepted the create; only its reply is lost
    tools = _main_tools(monkeypatch, ctx, owner)

    _run_denial_loop(ctx, tools, events)

    [(model, body, key)] = wire.posts
    assert model == ROUTE["model"] and body["creditApproval"] == _approval(wire)
    assert wire.create_keys == list(gateway.accepted_operations) == [key]
    assert not wire.detail_reads and not gateway.acks and not gateway.cancels
    assert [row["state"] for row in attempt_rows_in_start_order(ctx.drive_root)] == ["unresolved"]


def test_stop_cancels_the_accepted_credit_operation_without_an_extra_send(setup, monkeypatch):
    root, gateway, client = setup
    wire = _wire(monkeypatch, root, gateway, max_posts=1)
    gateway.pending = True
    write_task_result(root, "task-one", "running", root_task_id="task-one")

    with pytest.raises(ClaudexorModelError) as refusal:
        client.chat([{"role": "user", "content": "Do not continue after Stop"}], MODEL,
                    model_poll_control=lambda: "cancelled" if gateway.accepted_operations else None,
                    wait_for_resources=False)

    assert refusal.value.control_reason == "cancelled"
    [(model, body, _)] = wire.posts
    assert model == ROUTE["model"] and body["creditApproval"] == _approval(wire)
    assert gateway.cancels == [("op-0", "host_cancelled")]
    assert not gateway.acks
    assert [row["state"] for row in attempt_rows_in_start_order(root)] == ["unresolved"]


def test_credit_balance_cannot_wake_an_existing_quota_wait(live_wait, monkeypatch):
    root, gateway, client, owner, events, _ = live_wait
    wire = _wire(monkeypatch, root, gateway, max_posts=1)
    wire.credits_usable = False  # no paid continuation when the initial send reaches exhausted usage
    monkeypatch.delattr(client, "claudexor_model_catalog")  # restore the real HTTP catalogue consumer
    monkeypatch.delattr(client, "claudexor_model_sources")

    def next_poll(_seconds):
        # The first passive read saw credits, but included usage is still exhausted.
        assert wire.catalogs
        assert owner.owner_control is None, "Unexpected additional wait poll"
        owner.owner_control = lambda: "cancelled"

    monkeypatch.setattr(model_wait.time, "sleep", next_poll)
    original_catalog = wire.catalog

    def replenish_at_passive_read(params):
        wire.credits_usable = True  # money changed while the wait was open; the grant did not
        return original_catalog(params)

    monkeypatch.setattr(wire, "catalog", replenish_at_passive_read)
    with pytest.raises(model_wait.ModelWaitInterrupted, match="cancelled"):
        client.chat([{"role": "user", "content": "Keep the original turn"}], MODEL, model_role="main")

    assert len(wire.posts) == 1 and len(gateway.accepted_operations) == 1
    assert all("creditClient" not in params for params in wire.catalogs)
    waits = [row for row in list(events.queue) if row.get("type") == "task_model_wait"]
    assert any(row["state"] == "waiting" and row["reason"] == "quota" and row["auto_continue"] for row in waits)
    assert [row["resolution"] for row in waits if row["state"] == "resolved"] == ["cancelled"]
    assert [row["state"] for row in attempt_rows_in_start_order(root)] == ["released"]


@pytest.mark.parametrize("late_charge", [False, True], ids=["wake-can-use-credit", "other-wake-spent-allowance"])
def test_clock_wake_binds_its_real_allowance_before_model_create(setup, clock, monkeypatch, late_charge):
    root, gateway, client = setup
    wire = _wire(monkeypatch, root, gateway, max_posts=1)
    # The existing clock fixture provides the lane, not the amount in this case.
    # Share the worker's private payer ledger with the real clock allowance reader.
    monkeypatch.setattr(clock.clock, "_drive_root", root)
    monkeypatch.setattr(consciousness, "allowance_window", consciousness_allowance.allowance_window)
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "3.00")
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", MODEL)
    monkeypatch.setattr(subagent_runtime, "apply_task_start_settings_or_disclose",
                        lambda *_a: task_settings_snapshot({}, os.environ))
    assert clock.clock.tick(now=clock.clock.next_wake_at + 1) == "launched"
    [launch] = clock.launches
    task = launch["task"]
    assert task["metadata"]["root_cost_ceiling_usd"] == 3.0
    assert task["metadata"]["root_cost_ceiling_source"] == "allowance"
    # Late settlement from a different wake changes only the rolling allowance;
    # the already bound wake's own root and the installation wallet still have room.
    if late_charge:
        _settle(root, cost=3.0, cost_final=True, task_id="earlier-wake", root_task_id="earlier-wake",
                category="consciousness")
        assert consciousness_allowance.allowance_window(root)["status"] == "exhausted"

    def wake_body(wake):
        scope = money.current_usage_scope()
        assert (scope.category, scope.consciousness_cause, scope.root_task_id, scope.root_cost_ceiling_usd) == (
            "consciousness", "own", wake["id"], 3.0)
        role, account = task_model_binding(wake)
        assert role == "consciousness"
        ask = [{"role": "user", "content": "Reflect in one sentence."}]
        if late_charge:
            with pytest.raises(ClaudexorModelError) as refusal:
                client.chat(ask, MODEL, model_role=role, model_account_override=account, wait_for_resources=False)
            assert refusal.value.problem["code"] == "subscription_window_exhausted"
        else:
            answer, _ = client.chat(ask, MODEL, model_role=role, model_account_override=account, wait_for_resources=False)
            assert answer["content"] == "Primary answered"
        return []

    write_task_result(root, task["id"], "running", root_task_id=task["id"], metadata=task["metadata"])
    task_entry_agent(root, wake_body).handle_task(task)

    [(model, body, _)] = wire.posts
    assert model == ROUTE["model"]
    if late_charge:
        assert "creditApproval" not in body  # still permit an ordinary subscription attempt
    else:
        assert body["creditApproval"] == _approval(wire)
    [attempt] = [row for row in attempt_rows_in_start_order(root) if row["task_id"] == task["id"]]
    assert (attempt["category"], attempt["consciousness_cause"], attempt["state"]) == (
        "consciousness", "own", "released" if late_charge else "settled")


@pytest.mark.parametrize("outcome", ["failed", "completed"], ids=["failed-provider", "unusable-message"])
@pytest.mark.parametrize("credits", [True, False], ids=["credit-selected", "included"])
def test_failed_raw_reviewer_keeps_the_verified_credit_selection_during_money_read_contention(
    setup, monkeypatch, credits, outcome,
):
    from ouroboros import review_execution, review_ledger
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
    from ouroboros.store import StoreBusy

    root, gateway, client = setup
    # scope_review allows one resend after this generic terminal failure. A completed
    # result without a message is rejected by the adapter, with no resend or HTTP error.
    expected_creates = 2 if outcome == "failed" else 1
    wire = _wire(monkeypatch, root, gateway, max_posts=expected_creates)
    wire.enabled, wire.subscription_available = credits, not credits
    write_task_result(root, "task-one", "running", root_task_id="task-one")
    complete, observe = wire.complete, review_execution.observe_failed_review_send
    contended = []

    def failed_create(*args, **kwargs):
        problem = ({"code": "synthetic_provider_failure", "message": "Provider failed after accepting review."}
                   if outcome == "failed" else None)
        gateway.results[-1].update(outcome=outcome, message=None, problem=problem)
        return complete(*args, **kwargs)

    def observe_with_busy_ledger(observer, error):
        # A rejected reply still carries its bill but cannot qualify a density sample.
        assert error.physical_attempt_capture.density_scope == ""

        def fail_display_read(_root, *, allow_stale=False):
            assert allow_stale is True
            contended.append(error.physical_attempt_capture.attempt_id)
            raise StoreBusy("the short review billing read was contended", reason="contention")

        # Only the review's observation read fails. Reservation, settlement and the
        # control receipts precede it and remain real.
        with monkeypatch.context() as busy:
            busy.setattr(usage_store, "read", fail_display_read)
            return observe(observer, error)

    monkeypatch.setattr(wire, "complete", failed_create)
    monkeypatch.setattr(review_execution, "observe_failed_review_send", observe_with_busy_ledger)
    slot = ReviewSlot("critic", MODEL, session_profile=ROUTE["credentialProfileId"])
    context = SimpleNamespace(task_id="task-one", event_queue=None, pending_events=[],
                              _review_paid_stamp=ReviewPaidStamp(lambda: None, fail_closed=True))
    # In-process review custody keys do not include the per-case data root.
    request = ReviewRequest(surface="scope_review", task_id="task-one", goal="Review the evidence",
                            retry_key=f"raw-credit-display:{root}")
    wave = run_review_request(request, slots=[slot], drive_root=root, llm=client, usage_ctx=context)
    (actor,) = wave.actors
    failure = "synthetic_provider_failure" if outcome == "failed" else "response_rejected"
    assert (actor["status"], actor["operation_state"], actor["failure_code"]) == (
        "error", "settled", failure), actor["error"]
    keys = [key for _, _, key in wire.posts]
    assert len(keys) == expected_creates
    assert wire.create_keys == list(gateway.accepted_operations) == keys
    for model, body, _ in wire.posts:
        assert model == ROUTE["model"] and ("creditApproval" in body) is credits
        if credits:
            assert body["creditApproval"] == _approval(wire)
    assert len(wire.admissions) == (expected_creates if credits else 0)
    assert wire.detail_reads == [] and contended == keys
    events = [event for event in context.pending_events if event["type"] == "llm_usage"]
    assert [(event["ledger_attempt_ids"], event["usage"]["ledger_attempt_ids"]) for event in events] == [
        ([key], [key]) for key in keys]
    for event in events:
        assert (event["task_id"], event["slot_id"], event["source"]) == (
            "task-one", "critic", "review_substrate:scope_review")
        assert event["usage"]["cost"] is None and event["usage"]["cost_known"] is False
    assert actor["usage"]["physical_dispatch_observed"] is True and actor["usage"]["ledger_attempt_ids"] == keys
    assert actor["usage"]["cost"] is None and actor["usage"]["cost_final"] is False
    assert actor["usage"].get("credit_selection_observed", False) is credits
    assert [(row["attempt_id"], row["state"], row["cost_usd"]) for row in attempt_rows_in_start_order(root)] == [
        (key, "settled", None) for key in keys]
    (recorded,) = review_ledger.build_rows({"triad_raw": [actor], "structured": {"rows": wave.slot_roster}})
    assert (recorded["cost_kind"], recorded["cost_usd"]) == ("unknown" if credits else "subscription", None)
