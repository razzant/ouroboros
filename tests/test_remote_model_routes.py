"""Main on another computer has one home, its route ``claudexor@<name>::<source>=<model>``, and one resolver
(``provider_models.parse_model_route`` → ``llm_routing.resolve_target`` → the Claudexor gateway of that engine).
Every reader of Main's route (directly, as Light "as Main", or through a role's account) gets the remote route and
either reaches that computer or refuses typed; nothing runs it with this Mac's own accounts instead."""

from __future__ import annotations

import pathlib
import re

import pytest

from tests._shared import saved_settings

REMOTE = "claudexor@build-box::codex=gpt-6"
ROW = {"name": "build-box", "ssh_host": "build.invalid", "trusted": True}
REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def document(monkeypatch):
    doc = {"OUROBOROS_MODEL": REMOTE, "OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_MAIN": "",
           "OUROBOROS_ENGINE_CONNECTIONS": [dict(ROW)]}
    from ouroboros import model_slots, route_choice

    reader = lambda key, default=None: doc.get(key, default)  # noqa: E731
    monkeypatch.setattr(model_slots, "runtime_setting", reader)
    monkeypatch.setattr(route_choice, "runtime_setting", reader, raising=False)
    return doc


def test_the_route_is_valid_and_names_its_engine():
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model, parse_model_route

    route = parse_model_route(REMOTE)
    assert route.valid and route.kind == "claudexor" and route.connection == "build-box"
    assert claudexor_engine(REMOTE) == "build-box" and parse_claudexor_model(REMOTE) == ("codex", "gpt-6")


def test_every_main_reader_gets_the_remote_route(document):
    from ouroboros.model_slots import _main_model, get_light_model
    from ouroboros.route_choice import following_route

    assert _main_model() == REMOTE
    assert get_light_model() == REMOTE  # an empty Light is Main (ui_translation, project_naming, presence_runner)
    for role in ("main", "light", "consciousness"):
        assert following_route(role, read=document.get) == (REMOTE, False)


@pytest.mark.parametrize(("overrides", "primary", "local", "account"), [
    ({}, REMOTE, False, "main-fixture"),
    ({"OUROBOROS_MODEL_LIGHT": ""}, REMOTE, False, "main-fixture"),
    ({"USE_LOCAL_LIGHT": True}, REMOTE, True, ""),
    ({"OUROBOROS_MODEL_LIGHT": "claudexor@second-box::codex=fixture-light"},
     "claudexor@second-box::codex=fixture-light", False, "light-fixture"),
    ({"OUROBOROS_MODEL": REMOTE + " (local)", "OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_MAIN": False},
     REMOTE + " (local)", False, "main-fixture"),
    ({"OUROBOROS_MODEL_SAFETY": "fixture-gguf (local)"}, "fixture-gguf", True, ""),
], ids=["omitted-light", "explicit-blank-light", "local-light", "other-engine-light", "network-id-with-label", "local-safety"])
def test_safety_binding_agrees_for_document_runtime_and_recipient(
        monkeypatch, overrides, primary, local, account):
    from ouroboros import model_slots, remote_recipients, route_choice
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, get_safety_model, model_role_option, route_binding
    from ouroboros.llm_routing import resolve_target
    from ouroboros.safety_config import safety_configuration
    from ouroboros.server_runtime import propose_unauthored_model_slots

    pins = {"main": "main-fixture"}
    if account == "light-fixture":
        pins["light"] = "light-fixture"
    document = {"OUROBOROS_MODEL": REMOTE, MODEL_ACCOUNTS_KEY: pins, **overrides}
    effective = propose_unauthored_model_slots(dict(document), set(document))
    projection = {key: value for key, value in effective.items() if value != ""}
    monkeypatch.setattr(model_slots, "runtime_setting", projection.get)
    monkeypatch.setattr(route_choice, "runtime_setting", projection.get)
    monkeypatch.setattr("ouroboros.settings_integrity.runtime_setting", projection.get)
    monkeypatch.setattr("ouroboros.deployment_policy.checker", lambda: None)
    monkeypatch.setattr(remote_recipients, "engines", lambda settings: {
        name: {"engine": name, "label": name, "ssh_host": f"{name}.invalid",
               "engine_home": "/fixture", "store": f"fixture-{name}",
               "principal": "fixture", "enabled": True}
        for name in ("build-box", "second-box")
    })

    assert route_choice.following_route("safety", read=effective.get) == (primary, local)
    assert route_choice.following_route("safety") == (primary, local)
    assert model_slots.safety_route() == (primary, local)
    assert get_safety_model() == model_slots.local_lane_label(primary, local)
    described = safety_configuration(document)
    assert (described[0], described[1], described[2][0]) == (primary, local, account)
    assert route_binding(primary, local, "safety") == (primary, local, account)
    if not local:
        assert model_role_option(MODEL_ACCOUNTS_KEY, "safety", settings=effective, model=primary, use_local=False) == account

    def shown(settings):
        return [(row["model"], row["recipient"]["engine"], row["recipient"]["source"])
                for row in remote_recipients.routes(settings) if row["role"] == "safety"]

    expected = [] if local else [(primary, "second-box" if "second-box" in primary else "build-box", "codex")]
    assert shown(effective) == shown(None) == expected
    if primary == REMOTE + " (local)" and not local:
        assert resolve_target(primary, {"OUROBOROS_ENGINE_CONNECTIONS": [ROW]})["resolved_model"] == "gpt-6 (local)"


def test_one_resolver_sends_to_that_engine_or_refuses_typed():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target

    target = resolve_target(REMOTE, {"OUROBOROS_ENGINE_CONNECTIONS": [dict(ROW)]})
    assert (target["provider"], target["connection"], target["source"]) == ("claudexor", "build-box", "codex")
    for rows in ([], [{**ROW, "name": "other"}]):  # an unknown computer: typed, never this Mac's engine
        with pytest.raises(ConnectionUnavailable):
            resolve_target(REMOTE, {"OUROBOROS_ENGINE_CONNECTIONS": rows})


def test_the_account_readers_take_the_remote_route_and_refuse_an_unreadable_one_typed(document):
    from ouroboros.capability_evidence import model_account_options
    from ouroboros.llm_attempt import ConnectionUnavailable

    options = model_account_options(REMOTE, role="main", settings=document)
    assert options["source_id"] == "codex"
    with pytest.raises(ConnectionUnavailable):
        model_account_options("claudexor@::codex=", role="main", settings=document)


_RAW = re.compile(r"""(startswith|removeprefix)\(\s*["']claudexor(::|@)|\[len\(\s*["']claudexor|["']claudexor::["']\s*\)\s*\]""")


def test_no_module_parses_a_claudexor_route_beside_provider_models():
    """The grammar lives in ``provider_models``; any other module asks it (a raw prefix test or slice would read
    ``claudexor@build-box::`` as no subscription at all, or as one of this Mac's)."""
    offenders = []
    for path in sorted((REPO / "ouroboros").rglob("*.py")):
        if path.name == "provider_models.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _RAW.search(line):
                offenders.append(f"{path.relative_to(REPO)}:{number}: {line.strip()}")
    assert offenders == []


def test_a_pin_of_another_computers_account_is_refused_typed_never_turned_into_auto():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, model_role_option

    doc = {"OUROBOROS_MODEL": "claudexor::codex=gpt-6", MODEL_ACCOUNTS_KEY: '{"main": "mac-pro"}',
           MODEL_CONTEXT_WINDOWS_KEY: '{"main": 200000}'}
    assert model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=doc, model="claudexor::codex=gpt-6") == "mac-pro"
    with pytest.raises(ConnectionUnavailable) as refused:
        model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=doc, model=REMOTE)
    assert refused.value.reason == "account_pinned_on_another_engine"
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "main", settings=doc, model=REMOTE) == 0  # unknown there


@pytest.mark.parametrize(("model", "local", "pin", "reason"), [
    ("claudexor@build-box::claude=another-model", False, "shared-name", ""),
    ("claudexor@build-box::codex=alternate", False, "shared-name", "account_pinned_on_another_source"),
    ("claudexor::claude=alternate", False, "shared-name", "account_pinned_on_another_engine"),
    ("claudexor@build-box::missing-source", False, "shared-name", "account_pin_binding_unconfirmed"),
    ("claudexor@build-box::codex=alternate", False, "", ""),
    ("openai::alternate", False, "shared-name", ""),
    ("claudexor@build-box::codex=alternate", True, "shared-name", ""),
])
def test_pin_stays_on_the_inherited_roles_subscription_binding(model, local, pin, reason):
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option_with_owner

    # Main and Safety use different sources; the pin of the inherited Light slot is Safety's binding.
    doc = {"OUROBOROS_MODEL": "claudexor@build-box::codex=main",
           "OUROBOROS_MODEL_LIGHT": "claudexor@build-box::claude=light",
           MODEL_ACCOUNTS_KEY: {"light": pin}}
    def option():
        return model_role_option_with_owner(MODEL_ACCOUNTS_KEY, "safety", settings=doc, model=model, use_local=local)

    if reason:
        with pytest.raises(ConnectionUnavailable) as refused:
            option()
        assert refused.value.reason == reason
    else:
        assert option() == ((pin, "light") if "claude=" in model else ("", "safety"))


def test_unconfigured_owner_pin_allows_local_codex_and_refuses_claude():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    doc = {"OUROBOROS_MODEL": "openai::gpt-5", MODEL_ACCOUNTS_KEY: {"main": "legacy-codex"}}
    assert model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=doc, model="claudexor::codex=m") == "legacy-codex"
    with pytest.raises(ConnectionUnavailable) as refused:
        model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=doc, model="claudexor::claude=m")
    assert refused.value.reason == "account_pinned_on_another_source"


def test_a_missing_or_blank_light_or_supervisor_keeps_its_pin_on_the_engine_it_follows():
    """An empty Light or Supervisor slot, missing or blank, is Main's route (``route_choice.following_route``), so its
    authored account binds on Main's engine instead of reading the shipped Light; another engine's pin still refuses."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    for light in ({}, {"OUROBOROS_MODEL_LIGHT": ""}):
        doc = {"OUROBOROS_MODEL": REMOTE, MODEL_ACCOUNTS_KEY: '{"light": "box-light"}', **light}
        for role in ("light", "safety"):
            assert model_role_option(MODEL_ACCOUNTS_KEY, role, settings=doc, model=REMOTE) == "box-light", (light, role)
        main_only = {**doc, MODEL_ACCOUNTS_KEY: '{"main": "box-main"}'}
        assert model_role_option(MODEL_ACCOUNTS_KEY, "safety", settings=main_only, model=REMOTE) == "box-main"
        with pytest.raises(ConnectionUnavailable) as refused:
            model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=doc, model="claudexor::codex=gpt-6")
        assert refused.value.reason == "account_pinned_on_another_engine"


def test_window_and_pin_follow_the_lane_a_send_really_takes(tmp_path, monkeypatch):
    """A role's window and pin are the facts of the engine its configured route names, read by the send's real lane:
    a local Light under a named Main is no remote engine whatever its text, a labelled id with its box off is a typed
    network id. The Light fit, the Settings preview (Light, and Safety following it) and the reviewer window pass that
    lane; another engine borrows neither, a local send takes no account, an explicit local Supervisor keeps its own
    window. No send: the probes, the catalog read and the dispatch are stubbed."""
    from ouroboros import capability_evidence as ce, config, context_fit, llm_routing, model_slots, response_limits
    from ouroboros import route_choice
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, model_role_option
    from ouroboros.primary_route_observation import fallback_route_words
    from ouroboros.provider_models import provider_for_model
    from ouroboros.reviewer_window import resolve_reviewer_window

    named, other = "claudexor@studio::codex=fixture-main", "claudexor@other::codex=fixture-main"
    window = {MODEL_CONTEXT_WINDOWS_KEY: '{"light": 65536}', "OUROBOROS_MODEL_LIGHT": ""}
    cases = {  # document, then the send Light's route takes (following_route) or another engine's
        "local-light": ({"OUROBOROS_MODEL": named, "USE_LOCAL_LIGHT": True}, (named, True)),
        "labelled-network": ({"OUROBOROS_MODEL": f"{named} (local)"}, (f"{named} (local)", False)),
        "plain-control": ({"OUROBOROS_MODEL": "claudexor::codex=fixture-main"}, ("claudexor::codex=fixture-main", False)),
        "other-engine": ({"OUROBOROS_MODEL": named}, (other, False)),
    }
    blank = ce.CapabilityEvidence(0, "unknown", "none", "fixture-fp")
    monkeypatch.setattr(response_limits, "probe_context_route", lambda *_a, **_kw: blank)
    monkeypatch.setattr(response_limits, "bind_context_route",
                        lambda route, _settings: route.update(_resolved_target=None, window_observation_fp=""))
    monkeypatch.setattr(response_limits, "dispatch_target", lambda *_a, **_kw: {})
    monkeypatch.setattr(ce, "probe", lambda *_a, **_kw: blank)
    monkeypatch.setattr(ce, "_claudexor_metadata_evidence", lambda *_a, **_kw: 1 / 0)  # never the live catalog
    monkeypatch.setattr(llm_routing, "resolve_target", lambda model, _settings=None: {"capability_route": {
        "provider": provider_for_model(model, use_local=False), "model": model, "base_url": ""}})

    def use(document):
        doc = {**window, **document}
        monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: doc.get(key, default))
        monkeypatch.setattr(route_choice, "runtime_setting", lambda key, default=None: doc.get(key, default),
                            raising=False)
        monkeypatch.setattr(config, "runtime_settings", lambda: dict(doc))
        return doc

    seen = {}
    for name, (document, (model, local)) in cases.items():
        doc = use(document)
        if name != "other-engine":
            assert route_choice.following_route("light", read=doc.get) == (model, local), name
        fit = context_fit.resolve_context_fit_route(
            {"model": model, "use_local_model": local, "model_role": "light"}, allow_fetch=False)[1]
        route = _active_main_route(doc, model_override=model, use_local_override=local)
        assert route["provider"] == ("local" if local else "claudexor"), name  # whose metadata an automatic window reads
        preview = {role: response_limits.response_limit_preview(tmp_path, dict(route), settings=doc, role=role)
                   for role in ("light", "safety")}
        reviewer = resolve_reviewer_window(model, use_local=local, model_role="light", allow_fetch=False)
        seen[name] = (fit.window_tokens, *(preview[role]["window"]["tokens"] or 0 for role in ("light", "safety")),
                      reviewer.asserted_window_tokens)
    assert seen == {"local-light": (65536,) * 4, "labelled-network": (65536,) * 4,
                    "plain-control": (65536,) * 4, "other-engine": (0,) * 4}

    doc = use({"OUROBOROS_MODEL": named, "USE_LOCAL_LIGHT": True, MODEL_ACCOUNTS_KEY: '{"light": "mac-light"}'})
    assert model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=doc, model=named, use_local=True) == ""
    assert "mac-light" not in fallback_route_words(None, named, True, "light", None)  # a local send names no account
    doc = use({"OUROBOROS_MODEL": f"{named} (local)", MODEL_ACCOUNTS_KEY: '{"light": "box-light"}'})
    assert ce.model_account_options(f"{named} (local)", role="light", settings=doc)["credential_profile_id"] == "box-light"
    with pytest.raises(ConnectionUnavailable) as refused:
        ce.model_account_options(other, role="light", settings=doc)
    assert refused.value.reason == "account_pinned_on_another_engine"
    doc = use({"OUROBOROS_MODEL": named, "OUROBOROS_MODEL_SAFETY": f"{named} (local)",
               MODEL_CONTEXT_WINDOWS_KEY: '{"light": 65536, "safety": 32768}'})
    assert route_choice.following_route("safety", read=doc.get) == (named, True)  # its label is its lane
    assert [model_role_option(MODEL_CONTEXT_WINDOWS_KEY, role, settings=doc, model=named, use_local=lane)
            for role, lane in (("safety", True), ("safety", False), ("light", False))] == [32768, 0, 65536]


def test_a_labelled_network_route_reads_window_metadata_where_its_send_goes():
    """With its box off a labelled id is a typed network id: Main's window route resolves it as its send does
    (``llm_routing.resolve_target`` through ``response_limits.bind_context_route``), so the bound capability endpoint
    and the dispatch endpoint are its named connection's, and the label stays in the native model id. The id on the
    local lane, a legacy label with no stated lane and USE_LOCAL_MAIN stay local; a fixed provider keeps its empty
    capability alias. Inert: a fixture document with loopback endpoints, no send."""
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.response_limits import _dispatch_route, bind_context_route

    lab, endpoint = "openai-compatible@lab::fixture-model", "http://127.0.0.1:41001/v1"
    doc = {"OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:41002/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture-builtin",
           "ANTHROPIC_API_KEY": "fixture-anthropic",
           "OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "lab", "base_url": endpoint,
                                      "api_key": "fixture-key"}]}

    def bound(model, lane, document=doc):
        route = _active_main_route(document, model_override=model, use_local_override=lane)
        bind_context_route(route, document)
        target = route["_resolved_target"]
        return (route["provider"], route["base_url"], target and target["base_url"], target and target["resolved_model"],
                _dispatch_route(route, target=target)[:2])

    for model, native in ((lab, "fixture-model"), (f"{lab} (local)", "fixture-model (local)")):
        assert bound(model, False) == ("openai-compatible", endpoint, endpoint, native,
                                       ("openai-compatible", endpoint)), model
    fixed = bound("anthropic::claude-fixture (local)", False)
    assert fixed[1:4] == ("", "https://api.anthropic.com/v1", "claude-fixture (local)"), "a fixed provider's alias stays empty"
    for model, lane, document in ((f"{lab} (local)", True, doc), (f"{lab} (local)", None, doc),
                                  (lab, None, {**doc, "USE_LOCAL_MAIN": True})):
        provider, base_url, target, _native, dispatch = bound(model, lane, document)
        assert (provider, target, dispatch) == ("local", None, ("local", "")), (model, lane)
        assert base_url == ("" if model.endswith(" (local)") else endpoint), "the local lane keeps its untyped fingerprint"


# --- a known lane travels beside its model: nothing reads it back from the text -------------------------------------

SUBSCRIPTION, LABELLED = "claudexor::codex=gpt-6", REMOTE + " (local)"


def test_a_route_is_read_on_the_lane_its_caller_states():
    """``parse_model_route``'s lane is the whole answer: a network id keeps a trailing label in its native model, as its
    send does, a local one names no engine, and only text that states no lane (an agent row, a catalog choice) reads
    the label. The control: without the label only a stated local lane is local."""
    from ouroboros.provider_models import claudexor_engine, parse_model_route, provider_for_model

    read = {lane: parse_model_route(LABELLED, use_local=lane) for lane in (False, True, None)}
    assert (read[False].kind, read[False].connection, read[False].model) == ("claudexor", "build-box", "codex=gpt-6 (local)")
    assert {(read[lane].kind, read[lane].connection) for lane in (True, None)} == {("local", "")}
    seen = {model: [(provider_for_model(model, use_local=lane), claudexor_engine(model, use_local=lane))
                    for lane in (False, True, None)] for model in (LABELLED, REMOTE)}
    there, here = ("claudexor", "build-box"), ("local", "")
    assert seen == {LABELLED: [there, here, here], REMOTE: [there, here, there]}


@pytest.mark.parametrize("model", [SUBSCRIPTION, SUBSCRIPTION + " (local)", REMOTE, LABELLED])
def test_an_ordinary_task_on_a_network_subscription_builds_its_request_with_that_transports_options(document, model):
    """What Main's round asks of a subscription, as the pure request it becomes: its own account, the shared cache key
    and neither flag that transport refuses, also where the native id ends in the label. No model is called. The
    controls: a key's route keeps both flags and has no key, and the local runtime is asked for none of them."""
    from ouroboros import llm_claudexor
    from ouroboros.llm_routing import resolve_target
    from ouroboros.task_pacing import main_loop_wire_options

    document.update(OUROBOROS_MODEL=model, OUROBOROS_MODEL_ACCOUNTS={"main": "main-fixture"})
    asked = {"allow_server_web_search": True, "bypass_response_cache": True}
    options = main_loop_wire_options(model, use_local=False, **asked)
    payload = llm_claudexor._request(resolve_target(model, document), [{"role": "user", "content": "fixture"}], None,
                                     {**options, "model_role": "main"})
    assert (payload["source"], payload["model"]) == ("codex", model.rpartition("=")[2])
    assert payload["account"] == {"mode": "pin", "profileId": "main-fixture"}
    assert payload["options"]["cacheKey"] == options["cache_affinity"] != ""
    for other, local, kept in (("openai/gpt-6 (local)", False, True), (model, True, False)):
        assert main_loop_wire_options(other, use_local=local, **asked) == {
            "stream": True, "cache_affinity": "", **dict.fromkeys(asked, kept)}, (other, local)


def test_a_fallbacks_engine_and_account_are_read_on_the_chains_one_box():
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.primary_route_observation import fallback_route_words

    doc = {"OUROBOROS_MODEL": SUBSCRIPTION, "OUROBOROS_MODEL_FALLBACKS": f"{LABELLED}, {SUBSCRIPTION}",
           MODEL_ACCOUNTS_KEY: {"fallback": ["box-fixture", "mac-fixture"]}}
    for box, pins in ((False, ["box-fixture", "mac-fixture"]), (True, ["", ""])):
        assert [model_role_option(MODEL_ACCOUNTS_KEY, f"fallback:{index}", settings={**doc, "USE_LOCAL_FALLBACK": box},
                                  model=model, use_local=box)
                for index, model in enumerate((LABELLED, SUBSCRIPTION))] == pins, box
    for saved in ("fixture-gguf", "fixture-gguf (local)"):  # a chain entry as older settings may hold it
        assert fallback_route_words(None, saved, True, "fallback:0", None) == "fixture-gguf (local)"


def test_a_wait_card_saves_a_model_on_the_lane_it_was_chosen_for():
    """A role with a local box keeps the id and its account; where the label is the lane (Vision, the Supervisor, an
    agent) such a network id would come back as this computer's runtime, so it is refused and nothing is saved."""
    import json

    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, apply_model_role_override, model_role_option

    reviewer = {"subagent_id": "rev", "enabled": True, "recommended_use": "fixture", "effort": "high", "route": {
        "kind": "api_model", "target_id": "openai::fixture", "credential_profile_id": ""}}
    before = {"OUROBOROS_MODEL": "openai::fixture", "OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [reviewer]})}
    network = {"model": SUBSCRIPTION + " (local)", "credential_profile_id": "fixture-pin", "use_local": False}
    saved = apply_model_role_override(before, role="light", **network)
    assert (saved["OUROBOROS_MODEL_LIGHT"], saved["USE_LOCAL_LIGHT"]) == (network["model"], False)
    assert model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=saved, model=network["model"], use_local=False) == "fixture-pin"
    for role in ("vision", "safety", "reviewer:rev"):
        with pytest.raises(ValueError, match="which this setting reads as this computer's runtime"):
            apply_model_role_override(before, role=role, **network)
        plain = apply_model_role_override(before, role=role, **{**network, "model": SUBSCRIPTION})
        assert SUBSCRIPTION in json.dumps(plain) and "fixture-pin" in json.dumps(plain), role
    for chosen in ("fixture-gguf", "fixture-gguf (local)"):
        local = apply_model_role_override(before, role="vision", model=chosen, credential_profile_id="", use_local=True)
        assert local["OUROBOROS_MODEL_VISION"] == "fixture-gguf (local)"


def test_a_new_task_is_sized_and_its_cost_counted_on_mains_own_lane(monkeypatch):
    """Before its first call a task that names no model is sized for the lane Main's box names, and Costs reads the same
    one: a key's route without a known price is no free local runtime because of how its id ends."""
    from ouroboros import config, context_fit
    from ouroboros.pricing import spend_coverage

    for box, provider, uncounted in ((False, "openai", ["all model roles"]), (True, "local", [])):
        doc = {"OUROBOROS_MODEL": "openai::fixture (local)", "USE_LOCAL_MAIN": box, "OPENAI_API_KEY": "fixture",
               "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}
        monkeypatch.setattr(config, "runtime_settings", lambda doc=doc: dict(doc))
        route, _settings = context_fit._context_route({"id": "fixture"})
        assert (route["provider"], bool(route["use_local"])) == (provider, box)
        assert spend_coverage(doc)[0] == uncounted, box


def test_a_save_judges_a_roles_computer_on_the_lane_the_role_runs_on():
    from ouroboros.remote_placement import remote_route_error

    for light, refused in (({"USE_LOCAL_LIGHT": False}, True), ({}, True), ({"USE_LOCAL_LIGHT": True}, False)):
        assert bool(remote_route_error({"OUROBOROS_MODEL_LIGHT": LABELLED, **light})) is refused, light
        assert bool(remote_route_error({"OUROBOROS_MODEL_LIGHT": LABELLED}, light)) is refused, light  # the box as saved
    assert remote_route_error({"OUROBOROS_MODEL_VISION": LABELLED}) == "", "Vision has no box: its label is its lane"
    assert remote_route_error({"OUROBOROS_MODEL_VISION": REMOTE}) and remote_route_error({"OUROBOROS_MODEL": LABELLED}) == ""


def test_a_partial_role_save_reads_the_saved_model_with_its_chosen_lane(monkeypatch):
    from ouroboros import provider_models, remote_placement

    seen = []
    def classify(model, *, use_local=None):
        seen.append((model, use_local))
        return ""

    monkeypatch.setattr(provider_models, "claudexor_engine", classify)
    stored = {"OUROBOROS_MODEL_LIGHT": "example/model", "USE_LOCAL_LIGHT": True}
    assert remote_placement.remote_route_error({"USE_LOCAL_LIGHT": False}, stored) == ""
    assert seen == [("example/model", False)]
    seen.clear()
    assert remote_placement.remote_route_error({"TOTAL_BUDGET": 35}, stored) == "" and not seen


HERE = "claudexor::codex=gpt-here"


@pytest.mark.parametrize(("stand_in", "switch", "account"), [
    (REMOTE, None, "box-light"),
    ("example/api-model", None, ""),
    (HERE, None, None),
    (REMOTE, {"model": HERE, "use_local": False}, None),
    (REMOTE, {"model": HERE, "use_local": False, "model_account_override": "here-light"}, "here-light"),
    (REMOTE, {"model": "fixture-gguf", "use_local": True}, ""),
], ids=["own-engine", "api-stand-in", "this-computer-stand-in", "switch-to-this-computer",
        "switch-with-its-account", "switch-to-local"])
def test_a_light_stand_in_carries_only_its_own_engines_pin(monkeypatch, tmp_path, stand_in, switch, account):
    """An empty Light follows Main on build-box, where its pin names an account. The saved fallback standing in for it
    while build-box is switched off, or a wait switch, carries that pin only on build-box; a route of this computer is
    refused before any send rather than spending this computer's account under build-box's name."""
    from ouroboros import consolidator, model_wait
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    reached = stand_in == REMOTE
    saved_settings(monkeypatch, tmp_path, OPENROUTER_API_KEY="fixture", OUROBOROS_MODEL=REMOTE, OUROBOROS_MODEL_LIGHT="",
                   OUROBOROS_MODEL_FALLBACKS="" if reached else stand_in,
                   OUROBOROS_ENGINE_CONNECTIONS=[{**ROW, "enabled": reached}],
                   **{MODEL_ACCOUNTS_KEY: {"light": "box-light", "fallback": ["here-fallback"]}})
    waiter = type("Waiter", (), {"overrides": {"light": switch}})() if switch else None
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: waiter)

    class Client:
        calls = []

        def chat(self, **values):
            self.calls.append(values)
            return {"content": "summary"}, {"cost": 0.0}

    client = Client()
    if account is None:
        with pytest.raises(ConnectionUnavailable) as refused:
            consolidator._light_dispatch_binding()
        assert refused.value.reason == "account_pinned_on_another_engine"
        text, usage = consolidator._call_consolidation_llm(client, "fixture prompt", "fixture fold")
        assert text == "" and client.calls == []
        assert [fact["preflight_only"] for fact in usage["_consolidation_errors"]] == [True]
    else:
        binding = consolidator._light_dispatch_binding()
        assert binding["model_account_override"] == account
        assert binding["model"] == (switch or {}).get("model", stand_in)


PINS = {"light": "dormant", "main": "main-pin", "fallback": ["first-pin", "second-pin"]}


@pytest.mark.parametrize(("chain", "local", "pins", "model", "account"), [
    (HERE, False, PINS, HERE, "first-pin"),
    (f"openai::fixture-spare, {HERE}", False, PINS, HERE, "second-pin"),
    ("", False, PINS, SUBSCRIPTION, "main-pin"),
    (f"{SUBSCRIPTION}, {SUBSCRIPTION}", False, PINS, SUBSCRIPTION, "first-pin"),
    (SUBSCRIPTION, True, PINS, SUBSCRIPTION, "main-pin"),
    (HERE, False, {"light": "dormant"}, HERE, ""),
    ("example/api-model", False, PINS, "example/api-model", ""),
], ids=["fallback", "second-fallback", "main", "equal-ids", "equal-id-on-the-local-lane", "slot-on-auto", "api-slot"])
def test_a_light_without_its_key_runs_on_the_lending_slots_account(monkeypatch, tmp_path, chain, local, pins, model, account):
    """Light names an API model whose key is gone and still holds a subscription account that route cannot use. The slot
    standing in for it brings its own account, Auto when it has none, also where two slots name the same model."""
    from ouroboros.consolidator import _light_dispatch_binding
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    saved_settings(monkeypatch, tmp_path, OPENROUTER_API_KEY="fixture", OUROBOROS_MODEL=SUBSCRIPTION,
                   OUROBOROS_MODEL_LIGHT="openai::fixture-light", OUROBOROS_MODEL_FALLBACKS=chain,
                   USE_LOCAL_FALLBACK=local, **{MODEL_ACCOUNTS_KEY: pins})
    assert _light_dispatch_binding() == {"model": model, "use_local": False, "model_account_override": account}
