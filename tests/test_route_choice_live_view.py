"""Route keys read the settings document as it is now (``route_choice``), in a task or not.

A reused worker mirrors every task's effective values into its own environment at each task start
(``subagent_runtime.apply_task_start_settings``), so a key the owner cleared since would come back
from that mirror if the live view fell back to the environment. It never does: the view is the
effective document over ``skill_environ`` (this tree's own mirrored values dropped by digest, an
operator's own variable kept), memoised behind the document's stat; an unreadable document makes
credential keys unavailable rather than stale. Every other setting keeps the task's entry snapshot, and
so do the route keys of a process with no saved document at all (an env-configured one). A live read of a
document the owner's settings writer recorded also names the saved API connection it dispatches on, never by its key
(``provider_connections``); any other read names none.
"""

from __future__ import annotations

import contextlib
import json
import os

import pytest

from ouroboros import config, subagent_runtime
from ouroboros.provider_models import PROVIDER_KINDS
from tests.test_task_settings_snapshot import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated, sealed root


def _document(label, **extra):
    return {
        "OUROBOROS_MODEL": f"openai::{label}", "OUROBOROS_MODEL_LIGHT": f"openai::{label}-light",
        "OUROBOROS_MODEL_FALLBACKS": "", "OPENAI_API_KEY": f"key-{label}", "OPENROUTER_API_KEY": f"router-{label}",
        "OPENAI_COMPATIBLE_BASE_URL": f"https://{label}.invalid/v1", "OPENAI_COMPATIBLE_API_KEY": f"compat-{label}",
        "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": f"account-{label}"}),
        "OUROBOROS_EFFORT_TASK": "high" if label == "old" else "low", **extra,
    }


def _targets():
    from ouroboros.llm import LLMClient

    client = LLMClient()
    return {name: client._resolve_remote_target(f"{name}::probe") for name in ("openrouter", "openai", "openai-compatible")}


def test_reused_worker_cannot_resurrect_a_cleared_or_disabled_key(monkeypatch):
    """r2_opus §(3): the mirrored environment of a reused worker never serves a key the owner cleared."""
    save_owner(_document("old"))
    old_task = subagent_runtime.apply_task_start_settings()  # the worker's environment now mirrors every key
    assert os.environ["OPENROUTER_API_KEY"] == "router-old" and os.environ["OPENAI_COMPATIBLE_API_KEY"] == "compat-old"
    save_owner(_document("old", OPENROUTER_API_KEY="", OPENAI_API_KEY="", OPENAI_COMPATIBLE_API_KEY="",
                         OPENAI_COMPATIBLE_BASE_URL=""))
    # No new task started: the old task's bound snapshot and the worker's environment still hold the keys.
    with config.task_settings_scope(old_task):
        assert old_task.environ["OPENROUTER_API_KEY"] == "router-old"
        assert config.runtime_setting("OPENROUTER_API_KEY") is None and config.runtime_setting("OPENAI_API_KEY") is None
        targets = _targets()
        assert targets["openrouter"]["api_key"] == "" and targets["openai"]["api_key"] == ""
        compatible = targets["openai-compatible"]
        assert compatible["api_key"] == "" and compatible["base_url"] == "" and compatible["keyless"] is False
        assert "OPENROUTER_API_KEY" not in config.runtime_environ()  # a child (vision) gets no stale credential either
        assert config.runtime_settings()["OPENROUTER_API_KEY"] == ""
    assert os.environ["OPENROUTER_API_KEY"] == "router-old"  # the mirror itself is untouched: it is simply never read


def test_the_owners_manual_tariff_reaches_a_running_tasks_next_candidate_and_never_its_pinned_one():
    """A tariff the owner clears or changes in Settings prices no next candidate of a task already running (the table
    is a route key, never the task's entry snapshot); a candidate built before keeps the tariff it pinned."""
    from ouroboros.manual_pricing import attempt_fields

    target = {"provider": "openai-compatible", "usage_model": "openai-compatible/m", "base_url": "https://old.invalid/v1"}
    rates = {"input": 2, "cache_read": 0.5, "cache_write": 3, "output": 10}
    save_owner({**_document("old"), "OUROBOROS_MANUAL_PRICING": json.dumps({"openai-compatible::m": rates})})
    task = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(task):
        first = attempt_fields(target, {"model": "m"})
        assert first["cost_evidence"]["manual_tariff"] == {"key": "openai-compatible::m", **rates}
        save_owner({**_document("old"), "OUROBOROS_MANUAL_PRICING": json.dumps({"m": {**rates, "input": 4}})})
        assert attempt_fields(target, {"model": "m"})["cost_evidence"]["manual_tariff"]["input"] == 4
        save_owner({**_document("old"), "OUROBOROS_MANUAL_PRICING": ""})
        assert attempt_fields(target, {"model": "m"}) == {}
    assert first["cost_evidence"]["manual_tariff"]["input"] == 2  # the earlier candidate's own pin


def test_an_added_key_replaced_disabled_or_removed_mid_task_is_read_at_the_next_call(monkeypatch):
    """The named half of r2_opus §(3): within one task a replaced row key serves the next call, and a row
    the owner turns off or removes refuses there; the built-in key never stands in for it."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    row = {"kind": "openrouter", "name": "credits", "api_key": "row-old", "enabled": True}
    route = "openrouter@credits::anthropic/claude-opus-5.5"
    save_owner({**_document("old"), "OUROBOROS_CONNECTIONS": [row]})
    task = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(task):
        from ouroboros.llm import LLMClient

        assert LLMClient()._resolve_remote_target(route)["api_key"] == "row-old"
        save_owner({**_document("old"), "OUROBOROS_CONNECTIONS": [{**row, "api_key": "row-new"}]})
        assert LLMClient()._resolve_remote_target(route)["api_key"] == "row-new"
        for saved, reason in (([{**row, "enabled": False}], "disabled"), ([], "missing")):
            save_owner({**_document("old"), "OUROBOROS_CONNECTIONS": saved})
            with pytest.raises(ConnectionUnavailable) as refused:
                LLMClient()._resolve_remote_target(route)
            assert refused.value.reason == reason and "router-old" not in str(refused.value)


def test_without_a_saved_document_route_keys_read_as_every_other_key(monkeypatch):
    """An operator-run process (a bench harness, an env-configured container) has nothing to resurrect:
    its environment is the configuration, read as before, entry snapshot included."""
    from ouroboros import route_choice

    assert not config.SETTINGS_PATH.exists()
    monkeypatch.setenv("OUROBOROS_MODEL", "openai::env-main")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS", raising=False)
    assert route_choice.route_settings_view() is route_choice._ABSENT
    assert config.runtime_setting("OUROBOROS_MODEL") == "openai::env-main" and config.runtime_setting("OPENAI_API_KEY") == "env-key"
    assert config.runtime_setting("OUROBOROS_MODEL_FALLBACKS", "") == ""  # no proposal stands in for an absent chain
    task = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(task):
        monkeypatch.setenv("OUROBOROS_MODEL", "openai::later")
        assert config.runtime_setting("OUROBOROS_MODEL") == "openai::env-main"  # the entry snapshot, as before


def test_a_genuine_operator_variable_still_serves_the_built_in(monkeypatch):
    """An operator's own variable (Docker ``-e``) stands in for a key the document never authored."""
    save_owner({"OUROBOROS_MODEL": "openai::main", "OPENAI_API_KEY": "key-doc"})
    monkeypatch.setenv("OPENROUTER_API_KEY", "operator-key")
    task = subagent_runtime.apply_task_start_settings()
    save_owner({"OUROBOROS_MODEL": "openai::main", "OPENAI_API_KEY": ""})  # the owner clears the authored key only
    with config.task_settings_scope(task):
        assert config.runtime_setting("OPENROUTER_API_KEY") == "operator-key"
        assert _targets()["openrouter"]["api_key"] == "operator-key"
        assert config.runtime_setting("OPENAI_API_KEY") is None  # cleared: the mirror of key-doc never answers


def test_two_rounds_of_one_worker_read_the_saved_model_and_key_between_them(monkeypatch):
    """r2_fable's runner-up: a save between two rounds of one task reaches round 2; round 1's own row stays."""
    from ouroboros import route_choice
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    save_owner(_document("old"))
    task = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(task):
        round_one = (config.runtime_setting("OUROBOROS_MODEL"), _targets()["openai"]["api_key"],
                     model_role_option(MODEL_ACCOUNTS_KEY, "main"), route_choice.following_route("main"))
        assert round_one == ("openai::old", "key-old", "account-old", ("openai::old", False))
        save_owner(_document("new"))
        round_two = (config.runtime_setting("OUROBOROS_MODEL"), _targets()["openai"]["api_key"],
                     model_role_option(MODEL_ACCOUNTS_KEY, "main"), route_choice.following_route("main"))
        assert round_two == ("openai::new", "key-new", "account-new", ("openai::new", False))
        assert config.get_light_model() == "openai::new-light"
        # The task's entry snapshot is untouched and still serves everything that is not a route key.
        assert task.environ["OUROBOROS_MODEL"] == "openai::old" and config.runtime_setting("OUROBOROS_EFFORT_TASK") == "high"
        assert config.runtime_settings()["OUROBOROS_EFFORT_TASK"] == "high"
        assert config.resolve_effort("task") == "high"


def test_an_unreadable_document_makes_credentials_unavailable_never_stale(monkeypatch):
    save_owner(_document("old"))
    task = subagent_runtime.apply_task_start_settings()
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    with config.task_settings_scope(task):
        assert config.runtime_setting("OPENAI_API_KEY") is None and _targets()["openai"]["api_key"] == ""
        assert "OPENAI_API_KEY" not in config.runtime_settings() and "OPENAI_API_KEY" not in config.runtime_environ()
        assert config.runtime_setting("OUROBOROS_MODEL") == "openai::old"  # a model name is not a credential: the entry view
        config.SETTINGS_PATH.unlink()  # repaired by moving it aside: a save never writes over an unreadable document
        save_owner(_document("new"))  # the failure is never memoised: the repaired document answers at once
        assert config.runtime_setting("OPENAI_API_KEY") == "key-new" and config.runtime_setting("OUROBOROS_MODEL") == "openai::new"


def test_structured_route_keys_keep_their_shapes_in_each_view(monkeypatch):
    """A saved connection list is a list in the settings view and JSON text in the env-shaped read;
    it is never exported to a child environment (``SETTINGS_KEYS_NOT_EXPORTED_TO_ENV`` semantics)."""
    rows = [{"kind": "openrouter", "name": "credits", "api_key": "secret-row", "enabled": True}]
    save_owner({**_document("old"), "OUROBOROS_CONNECTIONS": rows})
    task = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(task):
        assert config.runtime_settings()["OUROBOROS_CONNECTIONS"] == rows
        assert json.loads(config.runtime_setting("OUROBOROS_CONNECTIONS")) == rows
        assert config.runtime_setting("OUROBOROS_MODEL_ACCOUNTS") == json.dumps({"main": "account-old"}, separators=(",", ":"))
        assert "OUROBOROS_CONNECTIONS" not in config.runtime_environ()
        view = config.runtime_settings()
        view["OUROBOROS_CONNECTIONS"][0]["api_key"] = "mutated"  # a private copy, never the memo
        assert config.runtime_settings()["OUROBOROS_CONNECTIONS"] == rows


def test_the_live_view_is_the_same_object_until_the_document_or_operator_variables_change(monkeypatch):
    from ouroboros import route_choice

    save_owner(_document("old"))
    route_choice.route_settings_view()  # the loader's first read may persist a compat migration: one more stamp
    first = route_choice.route_settings_view()
    assert first is not None and route_choice.route_settings_view()[0] is first[0]
    monkeypatch.setenv("OPENROUTER_API_KEY", "operator-key")  # an operator variable is part of the key
    second = route_choice.route_settings_view()
    assert second[0] is not first[0] and second[1]["OPENROUTER_API_KEY"] == "router-old"  # the saved key still wins
    save_owner(_document("new"))
    assert route_choice.route_settings_view()[1]["OPENROUTER_API_KEY"] == "router-new"


def test_the_web_search_source_moves_with_its_model_within_a_task(monkeypatch):
    """Source and Model are one choice: a save during a task reaches its next search together, never the
    new Model under the Source the task started with."""
    from ouroboros.search_routes import resolve_web_search_route

    search = {"ANTHROPIC_API_KEY": "anthropic-key"}
    save_owner(_document("old", OUROBOROS_WEBSEARCH_BACKEND="anthropic", OUROBOROS_WEBSEARCH_MODEL="anthropic::old-search", **search))
    task = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(task):
        first = resolve_web_search_route()
        assert first["source"] == "anthropic"
        assert [leg["model"] for leg in first["legs"] + first["unavailable"]] == ["old-search"]
        save_owner(_document("old", OUROBOROS_WEBSEARCH_BACKEND="openai", OUROBOROS_WEBSEARCH_MODEL="gpt-new", **search))
        second = resolve_web_search_route()
        assert second["source"] == "openai" and "error" not in second and "ignored_legacy_model" not in second
        assert [(leg["source"], leg["model"]) for leg in second["legs"]] == [("openai", "gpt-new")]
        assert task.environ["OUROBOROS_WEBSEARCH_BACKEND"] == "anthropic"  # the entry snapshot itself is untouched


_ROUTER, _CREDITS = "anthropic/claude-opus-5.5", "openrouter@credits::anthropic/claude-opus-5.5"


def _account(route=_ROUTER):
    from ouroboros.llm import LLMClient

    return LLMClient()._resolve_remote_target(route).get("dispatch_account", "")


def test_a_live_route_names_the_saved_connection_it_dispatches_on(monkeypatch):
    """A later answer may wake its room only on the connection its call ran on (``extension_late_result``): a live
    read names that saved connection by the random revision the owner's settings writer recorded, never by its
    credential, the same through an unrelated save, a restart or another process, and anew only where that
    connection's own saved fields change."""
    from types import SimpleNamespace

    from ouroboros import provider_connections, route_choice
    from ouroboros.extension_late_result import _captured_route

    row = {"kind": "openrouter", "name": "credits", "api_key": "row-old"}
    unchanged = {**_document("old"), "OUROBOROS_CONNECTIONS": [row]}
    save_owner(unchanged)
    built_in, named = _account(), _account(_CREDITS)
    assert built_in.startswith("api:openrouter#") and named.startswith("api:openrouter@credits#")
    record = (config.DATA_DIR / "state" / "connection_revisions.json").read_text(encoding="utf-8")
    assert not any(secret in text for secret in ("router-old", "row-old", "key-old", "compat-old")
                   for text in (built_in, named, record))
    call = {"model": _ROUTER, "physical_provider": "openrouter", "physical_model": _ROUTER,
            "dispatch_account": built_in, "use_local": False, "processing_preference": ""}
    assert _captured_route(SimpleNamespace(_current_llm_call_meta=call))["dispatch_account"] == built_in

    save_owner({**unchanged, "OUROBOROS_TOOL_TIMEOUT_SEC": 601})  # an unrelated save
    assert (_account(), _account(_CREDITS)) == (built_in, named)
    monkeypatch.setattr(provider_connections, "_RECORD", ())  # a restart, or another process, reads the same files
    monkeypatch.setattr(route_choice, "_VIEW", None)
    assert (_account(), _account(_CREDITS)) == (built_in, named)

    save_owner({**unchanged, "OUROBOROS_TOOL_TIMEOUT_SEC": 601, "OPENROUTER_API_KEY": "router-replaced"})
    assert _account() not in ("", built_in) and _account(_CREDITS) == named  # only the replaced key's connection moves
    save_owner({**unchanged, "OUROBOROS_CONNECTIONS": [{**row, "api_key": "row-new"}]})
    assert _account(_CREDITS) not in ("", named)


def test_a_document_the_owner_writer_did_not_record_names_no_connection(monkeypatch):
    """A document the settings writer's record does not name (one saved before the first recorded save, an edit by
    hand, a writer that keeps no record) names no connection, so no earlier call's connection can match it; the next
    owner save gives a new random revision instead of carrying one from that document."""
    config.SETTINGS_PATH.write_text(json.dumps(_document("old"), indent=2), encoding="utf-8")  # an older install's
    assert _account() == ""
    save_owner(_document("old"))
    before = _account()
    assert before.startswith("api:openrouter#")
    on_disk = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    config.SETTINGS_PATH.write_text(json.dumps({**on_disk, "OUROBOROS_TOOL_TIMEOUT_SEC": 601}, indent=2),
                                    encoding="utf-8")  # an edit by hand, even one that leaves the connection alone
    assert _account() == ""
    save_owner({**_document("old"), "OUROBOROS_TOOL_TIMEOUT_SEC": 601})
    after = _account()
    assert after.startswith("api:openrouter#") and after != before


def test_no_connection_is_named_beside_an_operator_variable_override_or_unsaved_document(monkeypatch):
    """Where the call's credential may not be the saved one (an operator's variable, a one-off key or mapping, no
    saved document at all), nothing names a connection: such a call's later answer stays readable by its letter id."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import resolve_target

    monkeypatch.setenv("OPENROUTER_API_KEY", "operator-key")
    assert _account() == ""  # no saved document: the environment is the configuration
    save_owner(_document("old"))
    target = LLMClient()._resolve_remote_target(_ROUTER)
    assert target["api_key"] == "router-old" and "dispatch_account" not in target  # the variable could stand in
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert _account().startswith("api:openrouter#")
    assert "dispatch_account" not in resolve_target(_ROUTER, {"OPENROUTER_API_KEY": "mapping-key"})
    assert "dispatch_account" not in LLMClient(api_key="one-off")._resolve_remote_target(_ROUTER)


def test_without_a_revision_the_naming_identity_carries_the_document_it_read(monkeypatch):
    """Two empty accounts prove no connection: where no revision names one (an operator variable could stand in), the
    identity a naming call captures carries the generation of the document it read, equal at the send until a save,
    which then refuses before dispatch. No saved document keeps it empty on both sides; the accounted account stays
    empty and no credential reaches the identity."""
    from ouroboros import route_choice
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import expect_connection, resolve_target, target_connection_identity

    monkeypatch.setenv("OPENROUTER_API_KEY", "operator-key")
    assert target_connection_identity(resolve_target(_ROUTER))[3] == ""  # an operator's environment, as before
    save_owner(_document("old"))
    route_choice.route_settings_view()  # the loader's first read may persist a compat migration: one more stamp
    with route_choice.live_route_scope():
        captured = resolve_target(_ROUTER)
    identity = target_connection_identity(captured)
    assert "dispatch_account" not in captured and identity[3].startswith("document:")
    assert not any(secret in identity[3] for secret in ("operator-key", "router-old"))
    with expect_connection(_ROUTER, identity):
        assert target_connection_identity(LLMClient()._resolve_remote_target(_ROUTER)) == identity
    save_owner({**_document("old"), "OUROBOROS_TOOL_TIMEOUT_SEC": 601})
    with expect_connection(_ROUTER, identity), pytest.raises(ConnectionUnavailable) as refused:
        LLMClient()._resolve_remote_target(_ROUTER)
    assert refused.value.reason == "changed"


_READ_KEYS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "OPENAI_API_KEY")


def _entry_light(monkeypatch):
    """The entry view of an operator-run process: a local Light and a credential, nothing saved."""
    for key, value in (("OUROBOROS_MODEL", "openai::env-main"), ("OUROBOROS_MODEL_LIGHT", "env-local-light"),
                       ("USE_LOCAL_LIGHT", "true"), ("OPENAI_API_KEY", "env-key")):
        monkeypatch.setenv(key, value)


def test_the_one_reading_serves_each_view_as_the_per_key_reads_do(monkeypatch):
    """``live_reader`` reads the view once; it answers what ``runtime_setting`` answers per key, for a saved document,
    for none (the entry view) and for one that cannot be read (the entry view, credentials unavailable)."""
    from ouroboros import route_choice

    _entry_light(monkeypatch)

    def asked():
        reader = route_choice.live_reader()
        return {key: reader(key) for key in _READ_KEYS}, route_choice.following_route("light", read=reader)

    assert not config.SETTINGS_PATH.exists()
    answers, pair = asked()
    assert answers == {key: config.runtime_setting(key, "") for key in _READ_KEYS} and answers["OPENAI_API_KEY"] == "env-key"
    assert pair == ("env-local-light", True) == route_choice.following_route("light")
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    answers, pair = asked()
    assert answers == {key: config.runtime_setting(key, "") for key in _READ_KEYS} and answers["OPENAI_API_KEY"] == ""
    assert pair == ("env-local-light", True) == route_choice.following_route("light")  # a model name is no credential
    config.SETTINGS_PATH.unlink()
    save_owner(_document("old"))
    answers, pair = asked()
    assert answers == {key: config.runtime_setting(key, "") for key in _READ_KEYS} and answers["OPENAI_API_KEY"] == "key-old"
    assert pair == ("openai::old-light", True) == route_choice.following_route("light")  # the operator's own box stands in


def test_an_entry_task_snapshot_still_answers_before_the_process_environment(monkeypatch):
    from ouroboros import route_choice

    _entry_light(monkeypatch)
    task = subagent_runtime.apply_task_start_settings()
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "later-light")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "")
    with config.task_settings_scope(task):
        assert route_choice.following_route("light", read=route_choice.live_reader()) == ("env-local-light", True)
        assert route_choice.following_route("light") == ("env-local-light", True)  # the per-key read agrees
    assert route_choice.following_route("light", read=route_choice.live_reader()) == ("later-light", False)


@pytest.mark.parametrize("state", ["no document", "an unreadable document", "a saved document"])
def test_a_reading_names_one_configuration_whatever_a_save_does_after_it(monkeypatch, state):
    """Every field of one reader comes from the moment it was taken: a document that appears, is repaired or is
    replaced afterwards, and an environment its save rewrites, change no later field of it."""
    from ouroboros import route_choice

    _entry_light(monkeypatch)
    if state == "an unreadable document":
        config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    elif state == "a saved document":
        save_owner(_document("old"))
    reader = route_choice.live_reader()
    before = {key: reader(key) for key in _READ_KEYS}
    pair = route_choice.following_route("light", read=reader)
    if config.SETTINGS_PATH.exists():
        config.SETTINGS_PATH.unlink()
    save_owner(_document("new"))
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "later-light")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "")
    assert {key: reader(key) for key in _READ_KEYS} == before
    assert route_choice.following_route("light", read=reader) == pair
    assert pair == (("openai::old-light", True) if state == "a saved document" else ("env-local-light", True))
    assert route_choice.following_route("light", read=route_choice.live_reader()) == ("openai::new-light", False)
def test_an_unreadable_view_pins_inside_the_scope_like_any_other(monkeypatch):
    """The scope holds an unreadable view (None) as its one reading: a repair landing mid-scope never swaps the
    configuration under the slot, and the scope's reader keeps answering the entry view it captured."""
    from ouroboros import route_choice

    _entry_light(monkeypatch)
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    with route_choice.live_route_scope() as read:
        assert route_choice.route_settings_view() is None  # the unreadable view is held, not re-read
        before = read("OUROBOROS_MODEL_LIGHT")
        config.SETTINGS_PATH.unlink()
        save_owner(_document("new"))  # a repair landing mid-scope
        assert route_choice.route_settings_view() is None  # still the pinned unreadable view
        assert read("OUROBOROS_MODEL_LIGHT") == before  # one reading, never the repaired document
    assert route_choice.route_settings_view() is not None  # outside the scope the repaired document answers


def test_an_openai_plan_cannot_price_an_openrouter_route():
    from types import SimpleNamespace

    from ouroboros.loop_routes import request_fit_current
    from ouroboros.response_limits import dispatch_target

    save_owner(_document("old"))
    model = "openai/gpt-test"  # Bare model ID at OpenRouter, not a direct OpenAI connection.
    assert dispatch_target(model)["provider"] == "openrouter"
    assert not request_fit_current(SimpleNamespace(provider="openai", route_api_surface="chat_completions"), model, False)


@contextlib.contextmanager
def _live_openai_round(monkeypatch, before, failure=None, *, memory=None):
    """A named OpenAI route (``openai@work``) priced by a real fit and sent by the SDK into a ``MockTransport`` peer.

    Yields the round's parts with ``save`` (the owner's Settings save: the connection's API and key, or the
    connection removed), ``edited`` (a later save happened, so a ``failure`` injection applies), ``before_send`` (saves
    run one per ``call_llm_with_retry``, as the round's request prepares after every fit of it) and ``sent``: each
    POST's path, authorization, body and the API of every fit measured until then."""
    import queue
    from types import SimpleNamespace

    import httpx

    from ouroboros import capability_evidence, context, context_fit, loop, net_transport, response_limits, usage_accounting
    from ouroboros.llm import LLMClient
    from ouroboros.tools.registry import ToolRegistry

    model, effort = "openai@work::gpt-test", "high"
    task_id = "live-openai-api-switch"
    root = config.DATA_DIR  # set by the module's autouse isolated_runtime fixture
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    measured, sent = [], []
    native_fit, native_send = context_fit.measure_main_fit, loop.call_llm_with_retry
    native_rebind = loop._rebind_context_fit_plan
    live = SimpleNamespace(model=model, effort=effort, sent=sent, measured=measured, edited=False, before_send=[])

    def save(surface, key="fixture-named", connected=True):
        # Named route, not the built-in's (deliberately opposite) API or key.
        other = "chat_completions" if surface == "responses" else "responses"
        save_owner({"OUROBOROS_MODEL": model, "OPENAI_API_SURFACE": other, "OPENAI_API_KEY": "fixture-builtin",
                    "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_CONTEXT_MODE": "max",
                    "OUROBOROS_TASK_REVIEW_MODE": "off",
                    "OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "work", "api_key": key,
                                               "api_surface": surface}] if connected else []})

    def evidence(_root, route, *, task, **_options):
        if live.edited and failure == "metadata":
            raise RuntimeError("synthetic metadata read unavailable")
        return capability_evidence.CapabilityEvidence(180_000 if memory == "tight" else 500_000,
                                                       "confirmed", "metadata", "fixture-window")

    def measure(plan, *args, **kwargs):
        measured.append(plan.route_api_surface)
        return native_fit(plan, *args, **kwargs)

    def rebind(*args, **kwargs):
        if live.edited and failure == "view":
            raise RuntimeError("synthetic view rebuild unavailable")
        return native_rebind(*args, **kwargs)

    def send(*args, **kwargs):
        if live.before_send:
            live.before_send.pop(0)()  # the owner's save lands while this request prepares, every fit of it done
        return native_send(*args, **kwargs)

    def peer(request):
        path = request.url.path
        payload = json.loads(request.content)
        sent.append((path, request.headers.get("authorization"), payload, tuple(measured)))
        if path.endswith("/responses"):
            item = {"id": "msg_fixture", "type": "message", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}
            body = {"id": "resp_fixture", "object": "response", "model": "gpt-test", "status": "completed",
                    "output": [item], "usage": {"input_tokens": 100, "output_tokens": 2, "total_tokens": 102}}
            event = {"type": "response.completed", "sequence_number": 0, "response": body}
            sse = f"event: response.completed\ndata: {json.dumps(event)}\n\n"
        else:
            delta = {"index": 0, "finish_reason": "stop", "delta": {"role": "assistant", "content": "Done."}}
            body = {"id": "fixture", "object": "chat.completion", "model": "gpt-test", "created": 0,
                    "choices": [{**delta, "message": delta["delta"]}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102}}
            chunk = {**body, "object": "chat.completion.chunk", "choices": [delta]}
            sse = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        if payload.get("stream"):
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(200, json=body)

    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_kw: httpx.MockTransport(peer))
    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})
    monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: root)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(response_limits, "probe_context_route", evidence)
    monkeypatch.setattr(context_fit, "measure_main_fit", measure)
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", rebind)
    monkeypatch.setattr(loop, "call_llm_with_retry", send)
    save(before)
    live.save = save
    slot_snapshot = subagent_runtime.apply_task_start_settings()
    live.registry = registry = ToolRegistry(repo_dir=config.REPO_DIR, drive_root=root)
    live.owner = owner = registry._ctx
    owner.task_id, owner.task_metadata = task_id, {}
    owner.active_model, owner.active_use_local, owner.active_effort = model, False, effort
    live.schemas = schemas = [registry.get_schema_by_name("read_file")]
    assert schemas[0] and schemas[0]["function"]["name"] == "read_file"
    usage = {}
    owner._accumulated_usage = usage
    live.client = client = LLMClient()
    live.common = dict(llm=client, tools=registry, active_model=model, active_use_local=False, active_effort=effort,
                       max_retries=1, drive_logs=logs, task_id=task_id, round_idx=2, event_queue=queue.Queue(),
                       accumulated_usage=usage, task_type="task", drive_root=root, tool_schemas=schemas)

    with config.task_settings_scope(slot_snapshot), usage_accounting.usage_scope(
            usage_accounting.UsageScope(drive_root=root, task_id=task_id, root_task_id=task_id)):
        core = context_fit.ContextCore("SYSTEM", "BIBLE", "", "", "Identity", "Facts", '"Task."')
        if memory:
            from tests._context_fit_fixtures import _built_with_map_parts

            core, _ = _built_with_map_parts(root / "max-source", monkeypatch,
                headings=230 if memory == "tight" else 8,
                body="Its facts in detail. " * (165 if memory == "tight" else 20), ratio=1.0)
        old = context_fit.build_context_fit_plan(None, core, {"model": model, "use_local_model": False},
            preferred_mode="max", tool_schemas=schemas, reasoning_effort=effort,
            route_resolver=context._context_fit_route)
        if memory == "roomy":
            from dataclasses import replace

            old = replace(old, initial_mode="low")  # an already-folded Low, now with room for the optional Max
        assert old.route_api_surface == before
        if memory:
            assert old.initial_mode == "low" and old.core.memory_view is not None
        live.old = old
        owner.context_fit_plan, owner.active_context_mode = old, old.initial_mode
        live.messages = old.messages_for(old.initial_mode)
        yield live


@pytest.mark.parametrize("kind", [*PROVIDER_KINDS, "openai@work", "openai-compatible@work", "claudexor", "local"])
def test_a_plan_of_the_same_model_stays_current_on_every_provider(kind):
    """The fit and the dispatch name one provider for a model id, so an unchanged route never refits each round."""
    from types import SimpleNamespace

    from ouroboros.context_fit import _context_route
    from ouroboros.loop_routes import request_fit_current
    from ouroboros.response_limits import dispatch_target

    named = [{"kind": name, "name": "work", "api_key": "k", "base_url": "https://work.invalid/v1"}
             for name in ("openai", "openai-compatible")]
    save_owner(_document("old", OUROBOROS_CONNECTIONS=named))
    local = kind == "local"
    model = "vendor/m" if kind in ("openrouter", "local") else f"{kind}::{'codex=m' if kind == 'claudexor' else 'm'}"
    route, _settings = _context_route({"model": model, "use_local_model": local})
    assert local or dispatch_target(model)["provider"] == route["provider"] == kind.partition("@")[0]
    plan = SimpleNamespace(model=route["model"], provider=route["provider"], start_reasoning_effort="high",
                           route_api_surface=(route["_resolved_target"] or {}).get("api_surface", ""))
    assert request_fit_current(plan, model, local, "high")
    assert not request_fit_current(plan, model, not local, "high")
    assert not request_fit_current(plan, "vendor/other", local, "high")


def test_a_model_saved_between_the_prompt_and_the_first_round_refits_before_the_send(monkeypatch):
    """The prompt was fitted for one Main; my human saved another before the loop read its route. The route the loop
    holds never moves, so only the plan's own model tells that its view belongs to another window."""
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.loop_routes import bind_round_route

    with _live_openai_round(monkeypatch, "responses") as live:
        saved = "openai@work::gpt-other"
        live.owner.active_model = saved
        model, local, effort, plan, mode = bind_round_route(live.registry, live.messages, (saved, False, live.effort),
            live.old, live.old.initial_mode, "max", live.schemas, llm=live.client)
        assert (model, local, effort) == (saved, False, live.effort) and plan.model == saved
        result, _, _ = _call_round_model(_RoundModelCallContext(messages=live.messages, context_fit_plan=plan,
            active_context_mode=mode, **{**live.common, "active_model": saved}))
        assert result["content"] == "Done." and len(live.sent) == 1
        assert live.sent[0][3]  # measured on its own route: an unmeasured one goes out as a helper's, with no reply reserve
        again = bind_round_route(live.registry, live.messages, (saved, False, live.effort), plan, mode, "max",
                                 live.schemas, llm=live.client)
        assert again[3] is plan  # the refitted plan is current from now on


@pytest.mark.parametrize("rail", ["ordinary", "forced"])
@pytest.mark.parametrize("before,after,failure", [
    ("chat_completions", "responses", None),
    ("responses", "chat_completions", None),
    ("responses", "chat_completions", "metadata"),
    ("responses", "chat_completions", "view"),
])
def test_live_openai_api_surface_refits_next_send(monkeypatch, rail, before, after, failure):
    from ouroboros import loop_forced_finalization as forced, task_pacing
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.loop_round_limits import _RoundLimitContext
    from ouroboros.loop_routes import bind_round_route

    with _live_openai_round(monkeypatch, before, failure) as live:
        model, effort, old, messages, sent = live.model, live.effort, live.old, live.messages, live.sent
        registry, owner, client, schemas, common = live.registry, live.owner, live.client, live.schemas, live.common
        live.save(after)
        live.edited = True
        if rail == "ordinary":
            if failure == "view":
                with pytest.raises(RuntimeError, match="synthetic view rebuild unavailable"):
                    bind_round_route(registry, messages, (model, False, effort), old,
                                     old.initial_mode, "max", schemas, llm=client)
                assert not sent  # do not dial a new API using the stale fit after an unbuildable view
                return
            bound, local, acting_effort, plan, mode = bind_round_route(registry, messages,
                (model, False, effort), old, old.initial_mode, "max", schemas, llm=client)
            assert (bound, local, acting_effort) == (model, False, effort)
            result, _, _ = _call_round_model(_RoundModelCallContext(
                messages=messages, context_fit_plan=plan, active_context_mode=mode, **common))
            assert result["content"] == "Done."
        else:
            call = _RoundLimitContext(messages=messages, max_rounds=2, **common)
            assert forced._bind_forced_route(call) == (failure != "view")
            request, prepared = task_pacing.prepared_wrapup_candidate(
                call, list(messages), allow_server_web_search=False)
            if failure == "view":
                assert owner.context_fit_plan is old and owner._forced_physical_context is None
            assert forced._call_forced_model_once(call, initial_messages=prepared, admitted_request=request) == "Done."
        assert len(sent) == 1
        path, authorization, payload, shapes = sent[0]
        assert path == ("/v1/responses" if after == "responses" else "/v1/chat/completions")
        assert authorization == "Bearer fixture-named"
        assert ("input" in payload, "messages" in payload) == (after == "responses", after != "responses")
        if failure == "view":
            assert not shapes  # forced rail's existing unmeasured path, not stale physical fit
        else:
            assert shapes and set(shapes) == {after}
            assert owner.context_fit_plan.route_api_surface == after


@pytest.mark.parametrize("before,after", [("chat_completions", "responses"), ("responses", "chat_completions")])
@pytest.mark.parametrize("moment", ["after_bind", "after_fit", "after_fit_new_key", "after_fit_removed"])
def test_an_api_saved_after_the_round_bound_its_route_prices_the_one_request_sent(monkeypatch, before, after, moment):
    """Save during the checkpoint gap or after the final fit. The admitted POST must use the new API's
    measurement and its authorized key; removal admits no POST."""
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.loop_routes import bind_round_route

    key = "fixture-rotated" if moment == "after_fit_new_key" else "fixture-named"
    with _live_openai_round(monkeypatch, before) as live:
        bound, local, effort, plan, mode = bind_round_route(live.registry, live.messages, (live.model, False, live.effort),
            live.old, live.old.initial_mode, "max", live.schemas, llm=live.client)
        assert (bound, local, effort) == (live.model, False, live.effort) and plan.route_api_surface == before
        def moved():
            live.save(after, key=key, connected=moment != "after_fit_removed")

        if moment == "after_bind":
            moved()  # e.g. while ``working_checkpoint.save_ready`` runs, before the round call measures anything
        else:
            live.before_send = [moved]
        call = _RoundModelCallContext(messages=live.messages, context_fit_plan=plan, active_context_mode=mode, **live.common)
        result, _, _ = _call_round_model(call)
        if moment == "after_fit_removed":
            assert result is None and not live.sent  # the typed refusal at dispatch; no other key stands in
            return
        assert result["content"] == "Done."
        assert len(live.sent) == 1
        path, authorization, payload, shapes = live.sent[0]
        assert path == ("/v1/responses" if after == "responses" else "/v1/chat/completions")
        assert authorization == f"Bearer {key}"
        assert ("input" in payload, "messages" in payload) == (after == "responses", after != "responses")
        assert payload.get("tools") and shapes[-1] == after
        if moment != "after_bind":  # that change was deliberately saved after the old fit
            assert shapes[0] == before
        assert live.owner.context_fit_plan.route_api_surface == after and call.context_fit_plan.route_api_surface == after


@pytest.mark.parametrize("before,after", [("chat_completions", "responses"), ("responses", "chat_completions")])
def test_the_task_finishes_after_two_openai_api_saves_before_its_next_post(monkeypatch, before, after):
    """Two saves before dispatch must not end the task, drop prior work, or send either refused body."""
    import queue

    from ouroboros import loop
    from ouroboros.outcomes import derive_loop_outcome

    call_id = "call_prior_read"
    result_text = "A file was already read: violet-31."
    followup = "Use the prior read in the report."
    with _live_openai_round(monkeypatch, before) as live:
        live.messages.extend([
            {"role": "assistant", "content": "I will read the source.", "tool_calls": [{"id": call_id,
             "type": "function", "function": {"name": "read_file", "arguments": '{"path":"synthetic.txt"}'}}]},
            {"role": "tool", "tool_call_id": call_id, "content": result_text},
            {"role": "user", "content": followup},
        ])
        fits_at_save = []

        def save_after_fit(previous, surface, key):
            assert not live.sent and live.measured[-1] == previous
            fits_at_save.append(len(live.measured))
            live.save(surface, key=key)

        live.before_send = [lambda: save_after_fit(before, after, "fixture-named"),
                            lambda: save_after_fit(after, before, "fixture-final")]
        text, usage, trace = loop.run_llm_loop(
            messages=live.messages, tools=live.registry, llm=live.client,
            drive_logs=live.common["drive_logs"], emit_progress=lambda *_a, **_kw: None,
            incoming_messages=queue.Queue(), task_type="task", task_id=live.common["task_id"],
            event_queue=live.common["event_queue"], initial_effort=live.effort, drive_root=live.common["drive_root"])

        assert text == "Done."
        axes = derive_loop_outcome(text, usage, trace)["outcome_axes"]
        assert axes["lifecycle"]["status"] == "completed" and axes["execution"]["status"] == "ok"
        assert trace["tool_calls"] == []  # history was carried, not executed again
        assert not live.before_send and len(fits_at_save) == 2
        [(path, authorization, body, shapes)] = live.sent
        assert len(shapes) > fits_at_save[-1] and shapes[-1] == before
        assert authorization == "Bearer fixture-final" and body["model"] == "gpt-test"
        if before == "responses":
            assert path == "/v1/responses" and "messages" not in body
            rows = body["input"]
            assert any(row.get("type") == "function_call" and row.get("call_id") == call_id
                       and row.get("name") == "read_file" for row in rows)
            assert {"type": "function_call_output", "call_id": call_id, "output": result_text} in rows
        else:
            assert path == "/v1/chat/completions" and "input" not in body
            rows = body["messages"]
            assert any(call.get("id") == call_id and call.get(call.get("type"), {}).get("name") == "read_file"
                       for row in rows if row["role"] == "assistant" for call in row.get("tool_calls", []))
            assert any(row.get("role") == "tool" and row.get("tool_call_id") == call_id
                       and row.get("content") == result_text for row in rows)
        # Host facts may share an unsent user row. Require the follow-up in its visible text, on either API.
        user_texts = [row["content"] for row in rows if row.get("role") == "user"]
        assert any(followup in text for content in user_texts for text in (
            [content] if isinstance(content, str) else [p["text"] for p in content if p.get("type") in {"text", "input_text"}]))


def _ask_after_openai_low(live):
    """Keep a real accepted Low's recipient. Seed the actor's already-made choice, not its next view or admission."""
    from ouroboros import loop
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.tools.compact_context import bound_for

    prior = _RoundModelCallContext(messages=live.messages, context_fit_plan=live.old, active_context_mode="low",
                                   **live.common)
    result, _, _ = _call_round_model(prior)
    assert result["content"] == "Done." and len(live.sent) == 1
    capture = loop.last_physical_attempt_capture()
    assert capture.physical_context.rendered_mode == "low"
    recipient = bound_for(capture)
    assert recipient[:2] == ["openai", live.model] and len(recipient) == 4 and recipient[3]
    live.owner.context_fit_plan, live.owner.active_context_mode = prior.context_fit_plan, "low"
    live.owner._max_wish = {"sent": recipient}
    live.sent.clear()
    live.measured.clear()
    return prior.context_fit_plan, recipient


@pytest.mark.parametrize("rail,memory", [("ordinary", "roomy"), ("final", "roomy"), ("final", "tight")])
def test_late_openai_api_save_refits_the_send_deciding_a_max_ask(monkeypatch, rail, memory):
    """The save lands after measurement; both an attempted Max and its declined Low must use the actual API.

    The settings change both the API and the test credential. The next POST must use the new API and its
    measurement. The old recipient cannot authorize Max for this new key, even where there is room.
    """
    from ouroboros import loop, loop_forced_finalization as forced
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.loop_round_limits import _RoundLimitContext
    from ouroboros.loop_routes import final_request
    from ouroboros.tools.compact_context import bound_for

    with _live_openai_round(monkeypatch, "chat_completions", memory=memory) as live:
        low, recipient = _ask_after_openai_low(live)
        text = "The folded material stands. Continue the decision."
        live.messages.append({"role": "user", "content": text})
        common = {**live.common, "round_idx": 3}
        opened = []

        def moved():
            assert live.measured[-1] == "chat_completions" and not live.sent
            opened.append(len(live.measured))
            live.save("responses", key="fixture-new-recipient")

        live.before_send = [moved]
        if rail == "ordinary":
            call = _RoundModelCallContext(messages=live.messages, context_fit_plan=low, active_context_mode="low",
                                          **common)
            response, _, mode = _call_round_model(call)
            assert response["content"] == "Done." and mode == "low"
        else:
            call = _RoundLimitContext(messages=live.messages, max_rounds=2, **common)
            live.messages.append({"role": "user", "content": "[ROUND_LIMIT] Give the final answer."})
            with final_request("round_limit"):
                assert forced._call_forced_model_once(call) == "Done."
        [(path, authorization, body, shapes)] = live.sent
        assert path == "/v1/responses" and authorization == "Bearer fixture-new-recipient"
        assert "input" in body and "messages" not in body and body.get("tools")
        assert len(shapes) > opened[0] and shapes[-1] == "responses"
        wire = json.dumps(body, ensure_ascii=False)
        assert text in wire and ("[ROUND_LIMIT]" in wire) == (rail == "final")
        capture = loop.last_physical_attempt_capture()
        named = bound_for(capture)
        assert named[:2] == recipient[:2] and named[3] and named[3] != recipient[3]
        assert capture.physical_context.rendered_mode == "low" and live.owner._max_wish is None
        assert "It stays Low, temporarily, for the window." in wire
        assert live.owner.context_fit_plan.route_api_surface == "responses"


def test_refused_openai_max_restores_low_without_spending_the_timeout_repeat(monkeypatch):
    """A repeat was already available for the original input. The prepared Max's actual target rejects it before
    POST. Restore the Low and its rows instead of offering any different body under that same allowance."""
    from ouroboros.context_view_facts import FRESH_FACTS_KEY
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model

    with _live_openai_round(monkeypatch, "responses", memory="roomy") as live:
        low, _ = _ask_after_openai_low(live)
        latest = {"role": "user", "content": "Preserve this input beside my folded work."}
        live.messages.append(latest)
        prior_facts = [row["content"] for row in live.messages
                       if str(row.get("content", "")).startswith("[CONTEXT_FACTS]")]
        round_id = f"{live.common['accumulated_usage']['execution_id']}:round:3"
        replay = {"round_id": round_id, "first": {"failure_code": "provider_transient"},
                  "state": "granted", "budget_spent": False}

        def moved():
            assert call.unsent_max is not None and call.active_context_mode == "max"
            live.save("responses", key="fixture-rotated")
            call.accumulated_usage[TIMEOUT_REPEAT_KEY] = dict(replay)

        live.before_send = [moved]
        call = _RoundModelCallContext(messages=live.messages, context_fit_plan=low, active_context_mode="low",
                                      **{**live.common, "round_idx": 3})
        result, _, mode = _call_round_model(call)
        assert result is None and mode == call.active_context_mode == "low" and call.unsent_max is None
        assert not live.sent and not live.before_send
        assert call.accumulated_usage[TIMEOUT_REPEAT_KEY] == replay  # no dispatch claim was taken
        assert live.owner._max_wish is None and call.context_fit_plan is low
        assert call.accumulated_usage.get("_context_fit_mode") == "low" and FRESH_FACTS_KEY not in call.accumulated_usage
        assert latest in live.messages
        assert [row["content"] for row in live.messages
                if str(row.get("content", "")).startswith("[CONTEXT_FACTS]")] == prior_facts
        assert "did not go on this attempt: it was not bound for the connection" in json.dumps(live.messages)
