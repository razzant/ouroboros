"""Generic Settings saves: what one Save lands, what Undo restores, and what an undone choice reads.

#5044 (owner, 13.12.2026): a Save lands only the settings it decided and what they carry; every other saved value
stays as saved, and a value the launch environment supplies stays the environment's for the next launch.
#5229: removing a scalar exposes its launch input again in the server and at the next task start,
including in workers born during the edit and after Restart. Frozen work keeps its own snapshot.
#5233: Undo writes a stored budget at or below zero again only with the proof its change receipt returned.

Synthetic documents and environments only: no worker, task or real settings document is touched.
"""

from __future__ import annotations

import contextlib
import json
import os

import pytest
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._settings_http import isolated_settings as isolated_settings
from tests._settings_http import settings_app

APP = {"X-Ouroboros-Surface": "app", "X-Ouroboros-Actor": "owner"}  # the Settings page's own Save
KEY_A, KEY_B = "sk-or-v1-" + "a" * 64, "sk-or-v1-" + "b" * 64  # synthetic OpenRouter keys
DAILY, PER_TASK, TOOL = "OUROBOROS_CONSCIOUSNESS_DAILY_USD", "OUROBOROS_PER_TASK_COST_USD", "OUROBOROS_TOOL_TIMEOUT_SEC"
WAKE_MIN, WAKE_MAX = "OUROBOROS_BG_WAKEUP_MIN", "OUROBOROS_BG_WAKEUP_MAX"
REGION, REASON, MAIN = "MINIMAX_REGION", "OUROBOROS_RETURN_REASONING", "OUROBOROS_MODEL"
ZAI_PLAN, CHAT_FORMAT = "ZAI_PLAN", "LOCAL_MODEL_CHAT_FORMAT"
ENGINE, MUTATE = "OUROBOROS_NEW_SESSIONS_COMPUTER", "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS"
OBJECTIVE, MODE = "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE", "OUROBOROS_SUBAGENTS_MODE"
KEEP_ALIVE = "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE"
STANDING, EXTRA_CA = "OUROBOROS_STANDING_TOOLS", "OUROBOROS_EXTRA_CA_BUNDLE"
COMPUTERS = "OUROBOROS_SUBAGENT_COMPUTERS"
ROUNDS, LIFETIME = "OUROBOROS_MAX_ROUNDS", "OUROBOROS_TASK_ABS_CEILING_SEC"
LAUNCH_KEYS = ("TOTAL_BUDGET", "OPENROUTER_API_KEY", REGION, ZAI_PLAN, CHAT_FORMAT, REASON, MAIN, DAILY,
               PER_TASK, TOOL, WAKE_MIN, WAKE_MAX,
               ENGINE, MUTATE, OBJECTIVE, KEEP_ALIVE, STANDING, EXTRA_CA, COMPUTERS, MODE, ROUNDS, LIFETIME,
               "MCP_TOOL_TIMEOUT_SEC", "GIGACHAT_USER",
               "OUROBOROS_OR_PROVIDER", "OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS", "OUROBOROS_STARTER_SKILLS_TURN_ON",
               "OUROBOROS_MAX_WORKERS", "OUROBOROS_MODEL_MAX_CONCURRENCY", "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT")


@pytest.fixture
def document(isolated_settings, monkeypatch):
    """An isolated settings document, no launch input of the settings these tests read, no projection record and no
    Undo proof; ``_os_environ_isolation`` restores whatever a projection writes."""
    from ouroboros.gateway import owner_settings
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV

    for key in (*LAUNCH_KEYS, PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated_settings.parent))
    monkeypatch.setattr(owner_settings, "_undo_proofs", {})
    return isolated_settings


def _client(monkeypatch, document, *, project=False):
    """The real Save and settings seam; ``project`` keeps the environment projection that follows a Save."""
    from ouroboros import config
    from ouroboros.gateway import settings

    app = settings_app(monkeypatch, document)
    app.state.bind_host = "127.0.0.1"
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    app.routes.append(Route("/api/settings", settings.api_settings_get, methods=["GET"]))
    if project:
        monkeypatch.setattr(settings, "_apply_settings_to_env", config.apply_settings_to_env)
    return TestClient(app)


def _save(client, body):
    return client.post("/api/settings", json=body, headers=APP)


def _undo_body(key, response):
    row = response.json()["changes"][key]
    inverse = {"unset": [key]} if row.get("undo_unset", row.get("old_absent")) else {key: row["old"]}
    return {**inverse, "if_unchanged": {key: row["token"]}, **({"undo": {key: row["undo"]}} if "undo" in row else {})}


def _stored(document):
    return json.loads(document.read_text(encoding="utf-8"))


def _in_force(keys, environ=None):
    """The loader's values of ``keys`` as a process holding ``environ`` (default: this one's) reads them."""
    from ouroboros import config
    from ouroboros.settings_integrity import settings_read_environ

    with settings_read_environ(os.environ if environ is None else environ):
        loaded = config.load_settings()
    return {key: loaded[key] for key in keys}


@contextlib.contextmanager
def _process_environ(environ):
    """This process's environment is ``environ`` for the block, as a worker started with it holds it."""
    from ouroboros.settings_launch_inputs import process_shadows, set_process_shadows

    saved = dict(os.environ)
    private = dict(process_shadows())
    os.environ.clear()
    os.environ.update(environ)
    set_process_shadows({})
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)
        set_process_shadows(private)


def _refuse(*_args, **_kwargs):
    raise OSError("synthetic settings failure")


@pytest.mark.parametrize("provider_key", ["OPENROUTER_API_KEY", "AIMLAPI_API_KEY"])
def test_a_save_lands_only_its_choice_and_the_next_launch_reads_its_own_environment(document, monkeypatch, provider_key):
    """#5044, the reported case: saving the budget alone once wrote the whole view in force, the launch environment's
    API key, daily allowance and both wake-up bounds included, so the next launch with key B ran on key A."""
    from ouroboros import config

    document.write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    launch = {provider_key: KEY_A, DAILY: "3", WAKE_MIN: "600", WAKE_MAX: "7200"}
    for key, value in launch.items():
        monkeypatch.setenv(key, value)
    response = _save(_client(monkeypatch, document, project=True), {"TOTAL_BUDGET": 25})
    assert response.status_code == 200, response.text
    assert _stored(document) == {"TOTAL_BUDGET": 25}
    assert set(response.json()["changes"]) == {"TOTAL_BUDGET"} and KEY_A not in response.text
    monkeypatch.setenv(provider_key, KEY_B)
    assert config.load_settings()[provider_key] == KEY_B
    for key in launch:
        monkeypatch.delenv(key)
    assert _in_force(launch) == {key: config.SETTINGS_DEFAULTS[key] for key in launch}


def test_a_save_writes_and_reports_no_respelling_of_a_value_it_did_not_choose(document, monkeypatch):
    """#5044: the Save lower-cases a built-in connection's closed choice for its own checks; saving the budget alone
    once wrote that respelling and reported it as a change. The stored spelling stays as written."""
    document.write_text(json.dumps({"TOTAL_BUDGET": 10, "MINIMAX_REGION": "GLOBAL_EN"}), encoding="utf-8")
    response = _save(_client(monkeypatch, document), {"TOTAL_BUDGET": 25})
    assert response.status_code == 200, response.text
    assert _stored(document) == {"TOTAL_BUDGET": 25, "MINIMAX_REGION": "GLOBAL_EN"}
    assert set(response.json()["changes"]) == {"TOTAL_BUDGET"}


def test_a_mask_echo_is_reported_separately_from_retyping_the_secret(document, monkeypatch):
    stored, echo = " Bonjour-original", " Bonjour..."
    keys = ("MY_CUSTOM_TOKEN", "GITHUB_TOKEN")
    document.write_text(json.dumps(dict.fromkeys(keys, stored)), encoding="utf-8")
    client = _client(monkeypatch, document)
    view = client.get("/api/settings").json()
    assert all(view[k] == "Bonjour-..." for k in keys)
    response = _save(client, dict.fromkeys(keys, echo))
    assert response.status_code == 200 and response.json()["no_changes"]
    assert _stored(document) == dict.fromkeys(keys, stored) and "Bonjour" not in response.text
    assert response.json()["ignored_keys"] == dict.fromkeys(keys, "POST /api/settings")
    for value in (stored, "other-value", echo, echo):
        response = _save(client, dict.fromkeys(keys, value))
        assert response.status_code == 200 and not response.json().get("ignored_keys")
        assert _stored(document) == dict.fromkeys(keys, value)


def test_a_mask_stays_ignored_even_if_hot_reload_fails_after_the_write(document, monkeypatch):
    from tests._client_contract import assert_bound, declared

    document.write_text(json.dumps({"MY_CUSTOM_TOKEN": " Bonjour-original"}), encoding="utf-8")
    client = _client(monkeypatch, document)
    monkeypatch.setattr("ouroboros.gateway.settings._apply_settings_save_side_effects", _refuse)
    response = _save(client, {"MY_CUSTOM_TOKEN": " Bonjour...", "TOTAL_BUDGET": 25})
    assert response.status_code == 500 and response.json()["saved"] is True
    assert _stored(document) == {"MY_CUSTOM_TOKEN": " Bonjour-original", "TOTAL_BUDGET": 25}
    assert response.json()["ignored_keys"] == {"MY_CUSTOM_TOKEN": "POST /api/settings"}
    assert "ignored_keys" in declared(assert_bound("POST /api/settings", response))
    assert "Bonjour" not in response.text


def test_a_key_kept_in_a_save_stays_in_the_file_byte_for_byte_and_an_entered_one_lands_clean(document, monkeypatch):
    """Outer whitespace leaves a saved provider key where the key is handed on, never through another setting's Save."""
    rows = "OUROBOROS_CONNECTIONS"
    kept = {"OPENROUTER_API_KEY": f"\t{KEY_A}\r\n", "GIGACHAT_CREDENTIALS": f" {KEY_A}", "GITHUB_TOKEN": f" {KEY_A} ",
            "MY_CUSTOM_TOKEN": " Bonjour...", rows: [{"kind": "anthropic", "name": "added", "api_key": f"\n{KEY_A} "}, {
                "kind": "gigachat", "name": "added", "user": "u", "credentials": f"\t{KEY_A}\n", "password": f" {KEY_A} "}]}
    document.write_text(json.dumps({"TOTAL_BUDGET": 10, **kept}), encoding="utf-8")
    client = _client(monkeypatch, document)
    view = client.get("/api/settings").json()
    response = _save(client, {"TOTAL_BUDGET": 25, **{key: view[key] for key in kept}})
    assert response.status_code == 200, response.text
    assert _stored(document) == {"TOTAL_BUDGET": 25, **kept}
    entered = f" {KEY_B}\n"
    response = _save(client, {"OPENROUTER_API_KEY": entered, rows: [{**view[rows][0], "api_key": entered}, view[rows][1]]})
    assert response.status_code == 200, response.text
    assert _stored(document) == {"TOTAL_BUDGET": 25, **kept, "OPENROUTER_API_KEY": KEY_B,
                                 rows: [{**kept[rows][0], "api_key": KEY_B}, kept[rows][1]]}


@pytest.mark.parametrize("saved, expected, limit", [
    ({WAKE_MIN: 30, WAKE_MAX: " 35 "}, {WAKE_MIN: 60, WAKE_MAX: 60}, (60, 60)),
    ({WAKE_MAX: " 35 "}, {WAKE_MAX: 60}, (60, 60)),
    ({WAKE_MIN: " bad ", WAKE_MAX: " 060 "}, {WAKE_MIN: " bad ", WAKE_MAX: " 060 "}, (900, 60)),
])
def test_partial_save_lands_only_the_legacy_wake_floor_migration(document, monkeypatch, saved, expected, limit):
    document.write_text(json.dumps({"TOTAL_BUDGET": 10, **saved}), encoding="utf-8")
    monkeypatch.setenv(WAKE_MIN, "45")  # clamped in the view, never a disk migration when absent there
    keys = (WAKE_MIN, WAKE_MAX)
    assert _in_force(keys) == dict(zip(keys, limit))
    response = _save(_client(monkeypatch, document), {"TOTAL_BUDGET": 25})
    assert response.status_code == 200, response.text
    assert _stored(document) == {"TOTAL_BUDGET": 25, **expected}
    assert set(response.json()["changes"]) == {"TOTAL_BUDGET"}
    assert _in_force(keys) == dict(zip(keys, limit))


def test_an_explicit_choice_equal_to_the_value_in_force_lands_and_outranks_a_later_launch(document, monkeypatch):
    """#5044: the owner's choice lands even where it equals the launch input in force, so a later launch value does
    not replace it; the same choice saved again changes no byte."""
    document.write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    monkeypatch.setenv(DAILY, "3")
    client = _client(monkeypatch, document)
    first = _save(client, {DAILY: 3})
    assert first.status_code == 200 and first.json().get("no_changes") is True
    assert _stored(document) == {"TOTAL_BUDGET": 10, DAILY: 3}
    saved = document.read_bytes()
    assert _save(client, {DAILY: 3}).status_code == 200 and document.read_bytes() == saved
    monkeypatch.setenv(DAILY, "9")
    assert _in_force([DAILY]) == {DAILY: 3}


def test_a_chosen_cap_equal_to_its_former_shipped_value_lands_with_its_format_marker(document, monkeypatch):
    """#5044: a saved 10, 3, 6 or 14400 without its format marker reads as the value an older form saved on every save, never
    as a choice (``settings_scales.unchosen_saved_document``); a Save of exactly those numbers lands each with its
    marker, so each reads back as chosen."""
    from ouroboros import settings_scales as scales

    caps = {scales.OWNER_CAP_KEY: 10, scales.MODEL_CAP_KEY: 3, scales.SUBAGENT_CAP_KEY: 6, scales.WAKE_MAX_KEY: 14400}
    markers = dict.fromkeys((scales.OWNER_CAP_FORMAT_KEY, scales.MODEL_CAP_FORMAT_KEY, scales.SUBAGENT_CAP_FORMAT_KEY,
                             scales.WAKE_MAX_FORMAT_KEY), 1)
    document.write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    response = _save(_client(monkeypatch, document), caps)
    assert response.status_code == 200, response.text
    stored = _stored(document)
    assert {key: stored.get(key) for key in {**caps, **markers}} == {**caps, **markers}
    assert _in_force(caps) == caps


def test_a_first_save_keeps_the_values_a_fresh_install_reads(document, monkeypatch):
    """#5044 on a fresh install: the document a first Save creates keeps each value the document's absence put in
    force (the open bounds, Low context, Light coverage of the owner's work), so choosing the budget moves nothing
    else."""
    from ouroboros.settings_scales import EXISTING_DOCUMENT_DEFAULTS

    keys = tuple(EXISTING_DOCUMENT_DEFAULTS)
    before = _in_force(keys)
    response = _save(_client(monkeypatch, document), {"TOTAL_BUDGET": 25})
    assert response.status_code == 200, response.text
    assert _stored(document)["TOTAL_BUDGET"] == 25 and _in_force(keys) == before


@pytest.mark.parametrize("key,new,launch", [(ROUNDS, 15, None), (LIFETIME, 7200, None),
                                             (ROUNDS, 15, "33"), (LIFETIME, 7200, "3600")])
def test_undo_first_save_keeps_its_old_limit_or_exposes_its_launch_input(document, monkeypatch, key, new, launch):
    from ouroboros import config
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV

    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    if launch is not None:
        monkeypatch.setenv(key, launch)
    other = LIFETIME if key == ROUNDS else ROUNDS
    client = _client(monkeypatch, document, project=True)
    before = client.get("/api/settings").json()
    saved = _save(client, {key: new})
    assert saved.status_code == 200 and saved.json()["changes"][key]["old_absent"] is True
    assert saved.json()["changes"][key].get("undo_unset", True) is (launch is not None)
    undone = _save(client, _undo_body(key, saved))
    assert undone.status_code == 200, undone.text
    assert undone.json()["changes"][key]["new"] == before[key]
    assert client.get("/api/settings").json()[key] == config.load_settings()[key] == before[key]
    assert config.load_settings()[other] == before[other] == "unlimited"
    if launch is not None:
        assert key not in _stored(document)
        monkeypatch.setenv(key, str(int(launch) + 1))
        assert config.load_settings()[key] == int(launch) + 1
    else:
        assert _stored(document)[key] == "unlimited"


@pytest.mark.parametrize("key,launch,explicit", [(REGION, "CN_ZH", "global_en"), (ENGINE, "studio", "local"),
                                                (MUTATE, "off", "auto"), (ZAI_PLAN, "coding", "payg")])
@pytest.mark.parametrize("had_blank", [False, True], ids=["absent", "legacy-blank"])
def test_explicit_default_wins_but_undo_restores_launch_semantics(document, monkeypatch, key, launch, explicit, had_blank):
    from ouroboros import config
    from ouroboros.provider_models import resolve_minimax_base_url, resolve_zai_base_url
    from ouroboros.remote_placement import resolve_computer
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, successor_settings_environ

    baseline = {"TOTAL_BUDGET": 20, **({key: ""} if had_blank else {})}
    document.write_text(json.dumps(baseline), encoding="utf-8")
    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, launch)
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "advanced")
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    assert client.get("/api/settings").json()[key] == launch
    saved = _save(client, {key: ""})
    assert saved.status_code == 200, saved.text
    assert _stored(document) == {**baseline, key: explicit}
    assert client.get("/api/settings").json()[key] == explicit
    with _process_environ(successor_settings_environ()):
        fresh = config.load_settings()
        config.apply_settings_to_env(fresh)
        route = {"kind": "agent_session"}
        assert fresh[key] == explicit
        if key == ENGINE:
            assert resolve_computer("fixture", route, fresh) == ("", "settings", "")
        elif key == REGION:
            assert resolve_minimax_base_url(fresh[key]) == resolve_minimax_base_url()
        elif key == ZAI_PLAN:
            assert resolve_zai_base_url(fresh[key]) == resolve_zai_base_url()
        else:
            assert config.get_allow_mutative_subagents() is True  # Auto follows Advanced, not the launch's Off
        row = saved.json()["changes"][key]
        assert bool(row.get("old_absent")) is not had_blank
        inverse = _undo_body(key, saved)
        assert inverse.get("unset") == [key]  # an old blank and omission both inherit
        undone = _save(client, inverse)
        assert undone.status_code == 200, undone.text
        assert undone.json()["changes"][key]["new"] == config.load_settings()[key] == launch
        assert _stored(document) == {"TOTAL_BUDGET": 20}
        if key == ENGINE:
            assert resolve_computer("fixture", route, config.load_settings()) == ("studio", "settings", "")
        elif key == MUTATE:
            assert config.get_allow_mutative_subagents() is False
        elif key == ZAI_PLAN:
            assert resolve_zai_base_url(config.load_settings()[key]) == resolve_zai_base_url("coding")


def test_partial_save_keeps_legacy_metadata_and_owner_controls_on_their_own_writer(document, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_scales import LOCAL_FALLBACK_ONLY_KEY

    mode, context, language = "OUROBOROS_RUNTIME_MODE", "OUROBOROS_CONTEXT_MODE", "OUROBOROS_UI_LANGUAGE"
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "advanced")
    document.write_text(json.dumps({"TOTAL_BUDGET": 10, mode: "cyber_pro", context: "max", language: "en",
                                    "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false", "GITHUB_REPO": "",
                                    config.GITHUB_LOCAL_REVISION: "fixture-local-choice", LOCAL_FALLBACK_ONLY_KEY: False,
                                    "_fixture_metadata": {"state": "kept"}}), encoding="utf-8")
    before = _stored(document)
    response = _save(_client(monkeypatch, document, project=True),
                     {"TOTAL_BUDGET": 25, mode: "pro", context: "low", language: "fr", "GITHUB_REPO": ""})
    assert response.status_code == 200, response.text
    assert set(response.json()["ignored_keys"]) == {mode, context, language}
    assert set(response.json()["changes"]) == {"TOTAL_BUDGET"}
    assert _stored(document) == {**before, "TOTAL_BUDGET": 25}
    assert os.environ[mode] == "advanced" and config.load_settings()[mode] == "cyber_pro"


def test_new_named_openai_surface_lands_only_with_its_connection(document, monkeypatch):
    from ouroboros.provider_models import CONNECTIONS_KEY

    document.write_text(json.dumps({"TOTAL_BUDGET": 10, "_fixture_metadata": [1, "kept"]}), encoding="utf-8")
    monkeypatch.setenv(REGION, "cn_zh")
    rows = [{"kind": "openai", "name": "fixture", "api_key": "synthetic-openai-key", "enabled": True}]
    response = _save(_client(monkeypatch, document), {CONNECTIONS_KEY: rows})
    assert response.status_code == 200, response.text
    saved = _stored(document)
    assert set(saved) == {"TOTAL_BUDGET", "_fixture_metadata", CONNECTIONS_KEY}
    assert saved[CONNECTIONS_KEY][0]["api_surface"] == "responses"
    assert response.json()["changes"][CONNECTIONS_KEY]["withheld"] and rows[0]["api_key"] not in response.text


@pytest.mark.parametrize("launch", [
    {PER_TASK: "5", DAILY: "3", TOOL: "900"},
    {PER_TASK: " 5.00 ", DAILY: "03", TOOL: "0900"},
    {PER_TASK: "five", DAILY: "three", TOOL: "nine hundred"},
    {PER_TASK: "", DAILY: "", TOOL: ""},
    {},
], ids=["numbers", "respelled", "text", "blank", "absent"])
def test_undoing_a_saved_number_reads_its_launch_input_wherever_the_edit_was_in_force(document, monkeypatch, launch):
    """#5229: Undo back to absent reads each number's launch input again, or its default where none names a number:
    in the server, in work that was running (a next-task number keeps its snapshot, an immediate one follows the
    save), in a process that work started meanwhile, in a worker the pool started while the edit was in force when it
    takes its next job, and in the server a Restart starts. A text never rides the projection record."""
    from ouroboros import config
    from ouroboros.settings_integrity import (
        PROJECTED_SETTINGS_ENV,
        runtime_environ,
        runtime_setting,
        settings_read_environ,
        task_settings_scope,
        task_settings_snapshot,
    )

    keys = (PER_TASK, DAILY, TOOL)
    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")  # a launcher's server: a known, still empty projection
    for key, value in launch.items():
        monkeypatch.setenv(key, value)
    config.apply_settings_to_env(config.load_settings())  # the server's boot projection
    boot = _in_force(keys)
    running = task_settings_snapshot({}, dict(os.environ))  # a task that started before the edit
    client = _client(monkeypatch, document, project=True)
    edited = _save(client, {PER_TASK: 7.5, DAILY: 9, TOOL: 300})
    assert edited.status_code == 200, edited.text
    worker = dict(os.environ)  # a worker started while the edit is in force, reused after the Undo
    with task_settings_scope(running):
        child = runtime_environ()  # a process the running task starts meanwhile
    tokens = {key: edited.json()["changes"][key]["token"] for key in keys}
    undone = _save(client, {"unset": list(keys), "if_unchanged": tokens})
    assert undone.status_code == 200, undone.text
    assert not set(keys) & _stored(document).keys()
    assert {key: undone.json()["changes"][key]["new"] for key in keys} == boot
    restarted = dict(os.environ)  # a Restart: the next server projects the document onto what it inherits
    with settings_read_environ(restarted):
        config.apply_settings_to_env(config.load_settings(), environ=restarted)
    for environ in (os.environ, worker, child, restarted):
        assert _in_force(keys, environ) == boot
    with task_settings_scope(running):
        assert float(runtime_setting(PER_TASK)) == boot[PER_TASK] and int(runtime_setting(TOOL)) == boot[TOOL]
    if "five" in launch.values():
        assert not any(text in environ[PROJECTED_SETTINGS_ENV] for environ in (os.environ, worker, child, restarted)
                       for text in launch.values())


@pytest.mark.parametrize("region", ["CN_ZH", "cn_zh", "", None], ids=["uppercase", "lowercase", "blank", "absent"])
def test_text_and_flag_undo_across_launcher_server_restart_and_worker_entry(document, monkeypatch, region):
    from ouroboros import config
    from ouroboros.launcher_bootstrap import launch_settings
    from ouroboros.settings_integrity import (
        PROJECTED_SETTINGS_ENV, bind_worker_launch_inputs, runtime_environ, runtime_setting, skill_settings,
        successor_settings_environ, task_settings_scope, worker_launch_inputs,
    )
    from ouroboros.subagent_runtime import apply_task_start_settings

    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    if region is not None:
        monkeypatch.setenv(REGION, region)
    monkeypatch.setenv(REASON, "off")
    monkeypatch.setenv(MAIN, "fixture/launch-model")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY_A)
    launcher_load = lambda: skill_settings(config.load_settings)
    launch_settings(document.parent, document, launcher_load, config.apply_settings_to_env, attest_password=False)
    with _process_environ(successor_settings_environ()):
        config.apply_settings_to_env(launcher_load())
        client = _client(monkeypatch, document, project=True)
        first = _save(client, {"TOTAL_BUDGET": 25})
        assert first.status_code == 200, first.text
        assert not {REGION, REASON, MAIN, "OPENROUTER_API_KEY"} & _stored(document).keys()
        baseline = client.get("/api/settings").json()
        assert (baseline[REGION], baseline[REASON], baseline[MAIN]) == (region or "", False, "fixture/launch-model")
        old_worker = dict(os.environ), worker_launch_inputs()
        edited = _save(client, {REGION: "global_en", REASON: True, MAIN: "fixture/saved-model"})
        assert edited.status_code == 200, edited.text
        assert _stored(document)[REGION] == "global_en"
        frozen = apply_task_start_settings()
        assert frozen.settings[REASON] is True
        new_worker = dict(os.environ), worker_launch_inputs()
        restart = successor_settings_environ()  # while the file still shadows the launch input
        assert restart.get(REGION) == region
        assert "OPENROUTER_API_KEY" not in new_worker[1]
        with task_settings_scope(frozen):
            child = runtime_environ()
        assert child[REGION] == "global_en" and "cn_zh" not in child[PROJECTED_SETTINGS_ENV].lower()

        with _process_environ(restart):
            config.apply_settings_to_env(launcher_load())
            tokens = {key: edited.json()["changes"][key]["token"] for key in (REGION, REASON, MAIN)}
            undone = _save(client, {"unset": [REGION, REASON, MAIN], "if_unchanged": tokens})
            assert undone.status_code == 200, undone.text
            assert _stored(document).keys().isdisjoint((REGION, REASON, MAIN))
            for key in tokens:
                assert client.get("/api/settings").json()[key] == undone.json()["changes"][key]["new"] == baseline[key]
            with task_settings_scope(frozen):
                assert runtime_setting(REASON) == "True"  # task-start flag
                assert runtime_setting(MAIN) == baseline[MAIN]  # role reads live disk

        # The old forkserver environment can accompany a new worker's birth arguments.
        for inherited, inputs in (old_worker, new_worker, (old_worker[0], new_worker[1])):
            with _process_environ(inherited):
                bind_worker_launch_inputs(inputs)
                fresh = apply_task_start_settings().settings
                assert (fresh[REGION], fresh[REASON], fresh[MAIN]) == (baseline[REGION], baseline[REASON], baseline[MAIN])


@pytest.mark.parametrize("key,original,replacement", [
    (OBJECTIVE, "synthetic launch direction\n" + "keep this whole\n" * 64, "synthetic saved direction"),
    ("GIGACHAT_USER", "synthetic-operator-name", "synthetic-saved-name"),
    ("OUROBOROS_OR_PROVIDER", "resilience", "repro"),
])
def test_undo_recovers_text_through_private_worker_and_successor_carriers(document, monkeypatch, key, original, replacement):
    from ouroboros import config, settings_integrity as si
    from ouroboros.subagent_runtime import apply_task_start_settings

    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, original)
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    assert client.get("/api/settings").json()[key] == original
    saved = _save(client, {key: replacement})
    assert saved.status_code == 200, saved.text
    worker, inputs, restart = dict(os.environ), si.worker_launch_inputs(), si.successor_settings_environ()
    record = json.loads(worker[si.PROJECTED_SETTINGS_ENV])
    assert record[key] == si.env_digest(replacement) and key not in record.get("_shadowed_cap_inputs", {})
    assert restart[key] == inputs[key] == original
    undone = _save(client, _undo_body(key, saved))
    assert undone.status_code == 200 and undone.json()["changes"][key]["new"] == original
    assert key not in _stored(document)
    assert config.load_settings()[key] == os.environ[key] == original
    with _process_environ(worker):
        si.bind_worker_launch_inputs(inputs)
        assert apply_task_start_settings().settings[key] == original
        if key == OBJECTIVE:
            assert config.get_evolution_persistent_objective() == original.strip()
    with _process_environ(restart):
        assert config.load_settings()[key] == original


def test_a_default_endpoint_leaves_the_child_sdk_to_choose_its_own_base_url(document, monkeypatch):
    from ouroboros import config, settings_integrity as si

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    document.write_text("{}", encoding="utf-8")
    config.apply_settings_to_env(config.load_settings())
    child_base = si.runtime_environ().get("OPENAI_BASE_URL")
    assert child_base is None


@pytest.mark.parametrize("key,launch,replacement", [
    (OBJECTIVE, "launch-plan", "new plan"), (KEEP_ALIVE, "30m", "15m"),
    ("OPENAI_BASE_URL", "https://launch.example.invalid/v1", "https://saved.example.invalid/v1"),
    ("OUROBOROS_WEBSEARCH_MODEL", "openai::fixture-launch", "openai::fixture-saved"),
    pytest.param(STANDING, "ext_fixture", "ext_replacement", id="last-standing-skill"),
    pytest.param(EXTRA_CA, "missing-launch-ca.pem", "missing-saved-ca.pem", id="extra-ca"),
    pytest.param(CHAT_FORMAT, "chatml", "llama-2", id="chat-format"),
])
def test_an_explicit_clear_shadows_launch_but_a_legacy_empty_document_does_not(document, monkeypatch, key, launch, replacement):
    from ouroboros import config, settings_integrity as si
    from ouroboros.gateway.owner_settings import _owner_update_settings, _owner_write_settings
    from ouroboros.settings_defaults import EXPLICIT_BLANKS_KEY
    from ouroboros.subagent_runtime import apply_task_start_settings

    if key == EXTRA_CA:
        launch, replacement = (str(document.parent / name) for name in (launch, replacement))
    baseline = {key: "", "TOTAL_BUDGET": 25, "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:11434/v1"}
    document.write_text(json.dumps(baseline))
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, launch)
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)

    def consumer():
        if key == OBJECTIVE:
            return config.get_evolution_persistent_objective()
        if key == CHAT_FORMAT:
            from ouroboros.local_model import local_model_settings

            return local_model_settings(config.load_settings())[key]
        if key == "OPENAI_BASE_URL":
            from ouroboros.provider_models import legacy_openai_base_url

            value = legacy_openai_base_url()
            child_base = si.runtime_environ().get(key)
            assert child_base == (value or None)
            return value
        if key == "OUROBOROS_WEBSEARCH_MODEL":
            from ouroboros.search_routes import resolve_web_search_route

            return resolve_web_search_route()["model"]
        if key == STANDING:
            from ouroboros.tool_policy import configured_standing_tools

            return ", ".join(configured_standing_tools())
        if key == EXTRA_CA:
            from ouroboros.net_transport import ExtraCaBundleError, extra_ca_bundle, extra_ca_context

            # An unreadable configured CA refuses rather than silently falling back to base trust.
            # No TLS connection is needed: both real consumers must skip the missing file after Clear.
            try:
                assert extra_ca_bundle() is None
            except ExtraCaBundleError as exc:
                assert isinstance(exc.__cause__, FileNotFoundError)
                return exc.__cause__.filename
            assert extra_ca_context() is None
            return ""
        from ouroboros.llm_ollama_wire import payload_for
        from ouroboros.llm_routing import resolve_target

        route = resolve_target("openai-compatible::fixture-model")
        payload = payload_for(route, [{"role": "user", "content": "fixture"}], [], None, 16, "none", None,
                              stream=False, response_format=None, window=0, alternating=False)
        return payload.get("keep_alive")  # deliberately absent, never an empty keep_alive on the wire

    def read():
        settings = client.get("/api/settings").json()
        assert EXPLICIT_BLANKS_KEY not in settings and EXPLICIT_BLANKS_KEY not in settings["_meta"]["tokens"]
        return settings[key], settings["_meta"]["tokens"][key]

    before, old_token = read()
    assert before == consumer() == launch
    clear = _save(client, {key: "", "if_unchanged": {key: old_token}})
    assert clear.status_code == 200, clear.text
    installed = clear.json()["changes"][key]
    assert installed["new"] == "" and installed["undo_unset"] is True and installed["token"] != old_token
    assert _stored(document)[key] == "" and _stored(document)[EXPLICIT_BLANKS_KEY] == [key]
    assert read() == ("", installed["token"]) and si.runtime_setting(key) == ""
    cleared = None if key == KEEP_ALIVE else ""
    assert consumer() == cleared

    # An unrelated transform sees only the effective view, with no provenance fields; keep the decision on disk.
    _owner_update_settings(lambda current: {**current, "TOTAL_BUDGET": 26})
    config.save_settings(config.load_settings(), allow_elevation=True)  # intentionally persists the whole read
    assert read() == ("", installed["token"])
    worker, inputs, restart = dict(os.environ), si.worker_launch_inputs(), si.successor_settings_environ()
    assert inputs[key] == restart[key] == launch
    with _process_environ(worker):
        si.bind_worker_launch_inputs(inputs)
        with si.task_settings_scope(apply_task_start_settings()):
            assert si.runtime_setting(key) == "" and consumer() == cleared
    with _process_environ(restart):
        config.apply_settings_to_env(config.load_settings())
        assert read() == ("", installed["token"]) and consumer() == cleared
        edit = _save(client, {key: replacement})
        assert edit.status_code == 200 and EXPLICIT_BLANKS_KEY not in _stored(document)
        assert _undo_body(key, edit)[key] == ""  # Undo to the explicit blank, not to inheritance
        reverted = _save(client, _undo_body(key, edit))
        assert reverted.status_code == 200 and read() == ("", installed["token"])
        undo = _save(client, _undo_body(key, clear))
        assert undo.status_code == 200 and undo.json()["changes"][key]["new"] == launch
        assert key not in _stored(document) and EXPLICIT_BLANKS_KEY not in _stored(document)
        assert read()[0] == consumer() == launch

        _owner_write_settings(baseline, authored_keys=tuple(baseline))  # the legacy whole-writer spelling
        assert read() == (launch, old_token)


@pytest.mark.parametrize("key,getter,leaf", [
    ("OUROBOROS_SUBAGENT_WORKTREE_ROOT", "get_subagent_worktree_root", "subagent_worktrees"),
    ("OUROBOROS_SUBAGENT_PROJECTS_ROOT", "get_subagent_projects_root", "projects"),
])
def test_clearing_a_work_folder_selects_the_default_instead_of_the_launch_path(document, monkeypatch, key, getter, leaf):
    from ouroboros import config, launch_roots
    from ouroboros.server_runtime import apply_runtime_provider_defaults
    from ouroboros.settings_defaults import EXPLICIT_BLANKS_KEY
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, skill_settings, successor_settings_environ

    app_root = document.parent / "app"
    launch, default = str(document.parent / "launch"), str(app_root / leaf)
    monkeypatch.setenv("OUROBOROS_APP_ROOT", str(app_root))
    monkeypatch.setenv(launch_roots.BASIS_ENV, launch_roots.APP_ROOT_BASIS)
    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, launch)
    document.write_text(json.dumps({key: "", "TOTAL_BUDGET": 25}), encoding="utf-8")
    assert config.load_settings()[key] == launch  # the unmarked legacy blank inherits
    config.apply_settings_to_env(config.load_settings())
    consume = getattr(config, getter)
    assert consume() == launch
    client = _client(monkeypatch, document, project=True)
    saved = _save(client, {key: ""})
    assert saved.status_code == 200, saved.text
    assert _stored(document)[key] == "" and _stored(document)[EXPLICIT_BLANKS_KEY] == [key]
    assert consume() == default
    with _process_environ(successor_settings_environ()):
        # The restart carrier keeps operator input for the next read. Lifespan reads and projects the
        # effective document before it starts the supervisor and any worker can use a work folder.
        assert os.environ[key] == launch
        settings = apply_runtime_provider_defaults(skill_settings(config.load_settings))[0]
        assert settings[key] == "" and os.environ[key] == launch
        config.apply_settings_to_env(settings)
        assert consume() == default
        undo = _undo_body(key, saved)
        assert undo["unset"] == [key]
        undone = _save(client, undo)
        assert undone.status_code == 200, undone.text
        assert consume() == launch and key not in _stored(document) and EXPLICIT_BLANKS_KEY not in _stored(document)


def test_fallback_positional_write_binds_the_derived_order_and_issues_the_installed_token(document, monkeypatch):
    from ouroboros.gateway import settings
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    chain, windows, tiers = ("OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_CONTEXT_WINDOWS",
                             "OUROBOROS_MODEL_PROCESSING_PREFERENCES")
    keys = (chain, windows, "OUROBOROS_MODEL_ACCOUNTS", "USE_LOCAL_FALLBACK")
    document.write_text(json.dumps({"OPENAI_API_KEY": "fixture-key", "OPENAI_API_SURFACE": "chat_completions",
                                    "OUROBOROS_MODEL_SAFETY": "fixture/safety"}))
    client = _client(monkeypatch, document)
    monkeypatch.setattr(settings, "apply_runtime_provider_defaults", apply_runtime_provider_defaults)

    def read():
        view = client.get("/api/settings").json()
        return view[chain], {key: view["_meta"]["tokens"][key] for key in keys}

    shown, stale = read()
    assert shown.startswith("openai::")
    assert _save(client, {"OPENAI_API_SURFACE": "responses"}).status_code == 200
    changed, fresh = read()
    assert changed.startswith("openai::") and changed != shown
    assert {key for key in keys if fresh[key] != stale[key]} == {chain}
    before = document.read_bytes()
    refused = _save(client, {windows: {"fallback": [64_000]}, "if_unchanged": stale})
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere"
    assert document.read_bytes() == before

    assert _save(client, {tiers: {"vision": "standard"}}).status_code == 200
    assert read() == (changed, fresh)  # the chain token doesn't bind tiers it doesn't use
    applied = _save(client, {windows: {"fallback": [64_000]}, "if_unchanged": fresh})
    assert applied.status_code == 200 and chain not in _stored(document), applied.text
    _, conditions = read()
    set_chain = _save(client, {chain: "openai::fixture-a, openai::fixture-b", "if_unchanged": conditions})
    assert set_chain.status_code == 200 and set_chain.json()["changes"][chain]["token"] == read()[1][chain]


@pytest.mark.parametrize("role,follows_main", [("main", False), ("light", False), ("light", True)],
                         ids=["main", "light", "light-following-main"])
def test_role_option_write_binds_the_provider_shown_before_commit(document, monkeypatch, role, follows_main):
    from ouroboros.gateway import safety_settings, settings
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, model_role_local_key, model_role_option
    from ouroboros.provider_models import parse_model_route
    from ouroboros.server_runtime import apply_runtime_provider_defaults
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.settings_integrity import task_settings_scope
    from ouroboros.subagent_runtime import apply_task_start_settings

    for key in SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    windows = "OUROBOROS_MODEL_CONTEXT_WINDOWS"
    slot, locality = MODEL_ROLE_SETTINGS[role], model_role_local_key(role)
    route_slot = MAIN if follows_main else slot
    seed = {"OPENROUTER_API_KEY": KEY_A, "OUROBOROS_MODEL_SAFETY": "fixture/safety"}
    if follows_main:
        seed[slot] = ""
    document.write_text(json.dumps(seed), encoding="utf-8")
    client = _client(monkeypatch, document)
    endpoint = "/api/owner/safety-model"  # the Models editor writes Main/Light options through this door
    client.app.routes.append(Route(endpoint, safety_settings.api_owner_safety_model, methods=["POST"]))
    monkeypatch.setattr(settings, "apply_runtime_provider_defaults", apply_runtime_provider_defaults)
    keys = [windows, slot, locality]
    if follows_main:
        keys += [MAIN, model_role_local_key("main")]

    def read(provider):
        shown = client.get("/api/settings").json()
        assert parse_model_route(shown[route_slot]).kind == provider
        if follows_main:
            assert shown[slot] == ""
        return {key: shown["_meta"]["tokens"][key] for key in keys}

    def save(conditions, tokens=64_000):
        return client.post(endpoint, json={"settings": {windows: {role: tokens}}, "role_options": role,
                                           "if_unchanged": conditions}, headers=APP)

    stale = read("openrouter")
    switch = _save(client, {"OPENROUTER_API_KEY": "", "ANTHROPIC_API_KEY": "sk-ant-fixture"})
    assert switch.status_code == 200, switch.text
    fresh = read("anthropic")
    assert {key for key in keys if stale[key] != fresh[key]} == {route_slot}
    assert route_slot not in _stored(document)
    before = document.read_bytes()
    refused = save(stale)
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere", refused.text
    assert refused.json()["saved"] is False and document.read_bytes() == before

    assert _save(client, {"TOTAL_BUDGET": 25}).status_code == 200
    assert read("anthropic") == fresh  # a write unrelated to the role is no conflict
    if follows_main:
        before_missing = document.read_bytes()
        missing = save({key: token for key, token in fresh.items() if key != MAIN})
        assert missing.status_code == 409 and missing.json()["saved"] is False, missing.text
        assert document.read_bytes() == before_missing
        assert windows not in _stored(document)
    applied = save(fresh)
    assert applied.status_code == 200 and route_slot not in _stored(document), applied.text
    assert applied.json()["changes"][windows]["token"] == read("anthropic")[windows]
    with task_settings_scope(apply_task_start_settings()):
        assert model_role_option(windows, role) == 64_000

    lane_read = client.get("/api/settings").json()
    monkeypatch.setenv(locality, "true")
    changed_lane = client.get("/api/settings").json()
    assert changed_lane[locality] is True and lane_read[locality] is False
    before = document.read_bytes()
    refused = save({key: lane_read["_meta"]["tokens"][key] for key in keys}, tokens=96_000)
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere", refused.text
    assert document.read_bytes() == before


@pytest.mark.parametrize("case", ["scoped", "launch", "same-source", "local-lane", "explicit-maps", "same-valued", "route-only", "generic"])
def test_main_save_resets_only_carried_options_on_a_source_change(document, monkeypatch, case):
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY as accounts, MODEL_CONTEXT_WINDOWS_KEY as windows
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.settings_launch_inputs import role_map_layer_key

    light, local = "OUROBOROS_MODEL_LIGHT", "USE_LOCAL_MAIN"
    for key in (accounts, windows, tiers, local, "OUROBOROS_ENGINE_CONNECTIONS", "USE_LOCAL_LIGHT", "USE_LOCAL_CONSCIOUSNESS"):
        monkeypatch.delenv(key, raising=False)
    pins = {"main": "before", "light": "same-spelling", "consciousness": "other-role"}
    limits = {"main": 96_000, "light": 64_000, "vision": 24_000, "consciousness": 128_000}
    processing = {"light": "standard"}
    seed = {MAIN: "claudexor::codex=old", local: False, light: "", "OUROBOROS_MODEL_SAFETY": "",
            "OUROBOROS_MODEL_VISION": "claudexor::codex=vision", "OUROBOROS_MODEL_CONSCIOUSNESS": "",
            "USE_LOCAL_CONSCIOUSNESS": True, "LOCAL_MODEL_SOURCE": "fixture/local",
            "TOTAL_BUDGET": 91, tiers: processing}
    if case == "generic":  # ordinary Settings can change Main without moving this explicit checker
        seed["OUROBOROS_MODEL_SAFETY"] = "claudexor::codex=checker"
    for key, values in ((accounts, pins), (windows, limits)):
        if case == "launch":
            monkeypatch.setenv(key, json.dumps(values))
        else:
            seed[key] = values
    document.write_text(json.dumps(seed), encoding="utf-8")
    client = _client(monkeypatch, document)
    endpoint = "/api/owner/safety-model"
    client.app.routes.append(Route(endpoint, api_owner_safety_model, methods=["POST"]))
    read = client.get("/api/settings").json()
    assert json.loads(read[accounts]) == pins and json.loads(read[windows]) == limits
    tokens = {key: read["_meta"]["tokens"][key] for key in (MAIN, local, accounts, windows, tiers)}

    fields = {MAIN: "claudexor::claude=next"}
    if case == "same-source":
        fields[MAIN] = "claudexor@default::codex=next"  # normalized spelling, same engine and source
    elif case == "local-lane":
        fields = {local: True}
    elif case == "explicit-maps":
        fields[accounts] = {**pins, "main": "picked"}
    payload = {"settings": fields, "if_unchanged": tokens}
    if case in ("scoped", "launch", "same-source", "same-valued"):
        fields.update({accounts: {"main": pins["main"] if case == "same-valued" else "picked"},
                       windows: {"main": limits["main"] if case == "same-valued" else 120_000}})
        payload["role_options"] = "main"

    def press(conditions):
        if case == "generic":
            return _save(client, {**fields, "if_unchanged": conditions})
        return client.post(endpoint, json={**payload, "if_unchanged": conditions}, headers=APP)

    before = document.read_bytes()
    refused = press({**tokens, MAIN: "stale"})
    assert refused.status_code == 409 and refused.json()["saved"] is False and document.read_bytes() == before
    saved = press(tokens)
    assert saved.status_code == 200, saved.text
    after = client.get("/api/settings").json()
    disk = _stored(document)
    assert disk["TOTAL_BUDGET"] == 91 and json.loads(after[tiers]) == processing
    assert after["OUROBOROS_MODEL_SAFETY"] == seed["OUROBOROS_MODEL_SAFETY"]
    if case == "local-lane":
        assert after[local] is True and after[MAIN] == seed[MAIN]
    else:
        assert after[MAIN] == fields[MAIN]

    expected_pins, expected_limits = dict(pins), dict(limits)
    if accounts in fields:
        expected_pins["main"] = fields[accounts]["main"]
    if windows in fields:
        expected_limits["main"] = fields[windows]["main"]
    if case not in ("same-source", "local-lane"):
        for key, expected in ((accounts, expected_pins), (windows, expected_limits)):
            if not (case == "explicit-maps" and key == accounts):
                if key not in fields:
                    expected.pop("main")
                for role in ("light", "consciousness"):
                    expected.pop(role)
    if case == "launch":
        assert all(disk[role_map_layer_key(key)] is True for key in (accounts, windows))
        for role in ("light", "consciousness"):
            expected_pins[role], expected_limits[role] = "", 0  # suppress stale launch values; keep the independent Vision entry live
        assert json.loads(disk[accounts]) == expected_pins
        assert json.loads(disk[windows]) == {role: value for role, value in expected_limits.items() if role != "vision"}
    assert json.loads(after[accounts]) == expected_pins
    assert json.loads(after[windows]) == expected_limits
    for key in (accounts, windows):
        if json.loads(read[key]) != json.loads(after[key]):
            assert saved.json()["changes"][key]["token"] == after["_meta"]["tokens"][key]
    if case == "local-lane":
        fields[local] = False
        saved = press({key: after["_meta"]["tokens"][key] for key in tokens})
        assert saved.status_code == 200, saved.text
        back = client.get("/api/settings").json()
        assert back[local] is False and json.loads(back[accounts]) == pins and json.loads(back[windows]) == limits


@pytest.mark.parametrize("switch_source", [False, True])
def test_proposed_light_options_follow_the_dormant_source_across_local(document, monkeypatch, switch_source):
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY as pins, MODEL_CONTEXT_WINDOWS_KEY as windows

    local, light = "USE_LOCAL_MAIN", "OUROBOROS_MODEL_LIGHT"
    for key in (pins, windows, light, local, "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK", "OUROBOROS_ENGINE_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)
    document.write_text(json.dumps({MAIN: "claudexor::codex=fixture", "OPENROUTER_API_KEY": KEY_A,
        "LOCAL_MODEL_SOURCE": "fixture/local", pins: {"light": "fixture-pick"},
        windows: {"light": 64_000, "vision": 32_000}, "OUROBOROS_MODEL_VISION": "claudexor::codex=own"}))
    client = _client(monkeypatch, document)
    endpoint = "/api/owner/safety-model"
    client.app.routes.append(Route(endpoint, api_owner_safety_model, methods=["POST"]))

    def read():
        return client.get("/api/settings").json()

    def save(fields, before):
        response = client.post(endpoint, json={"settings": fields, "if_unchanged": {
            key: before["_meta"]["tokens"][key] for key in (MAIN, local, light, pins, windows)}}, headers=APP)
        assert response.status_code == 200, response.text
        return read()

    initial = read()
    assert initial[light] == "" and light not in initial["_meta"]["role_models_authored"]
    assert MAIN in initial["_meta"]["role_models_authored"]
    local_view = save({local: True}, initial)
    assert local_view[light] and light not in local_view["_meta"]["role_models_authored"]
    assert json.loads(local_view[pins]) == {"light": "fixture-pick"}
    assert json.loads(local_view[windows]) == {"light": 64_000, "vision": 32_000}
    if switch_source:
        local_view = save({MAIN: "claudexor::claude=fixture"}, local_view)
        assert local_view[local] is True and local_view[light]
        assert json.loads(local_view[pins]) == {} and json.loads(local_view[windows]) == {"vision": 32_000}
    back = save({local: False}, local_view)
    assert back[light] == "" and not back[local]
    assert json.loads(back[pins]) == ({"light": "fixture-pick"} if not switch_source else {})
    assert json.loads(back[windows]) == ({"light": 64_000, "vision": 32_000} if not switch_source else {"vision": 32_000})
    assert light not in _stored(document)


@pytest.mark.parametrize("explicit_fallback", [False, True])
def test_fallback_source_change_drops_only_unselected_positional_options(document, monkeypatch, explicit_fallback):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY as pins, MODEL_CONTEXT_WINDOWS_KEY as windows
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers

    chain, local = "OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_FALLBACK"
    for key in (pins, windows, tiers, chain, local, "OUROBOROS_ENGINE_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)
    document.write_text(json.dumps({MAIN: "claudexor::codex=main", "OUROBOROS_MODEL_SAFETY": "claudexor::codex=checker",
        chain: "claudexor::codex=old, claudexor::claude=kept", local: False,
        pins: {"fallback": ["picked", "neighbor"], "main": "own"}, windows: {"fallback": [64_000, 96_000], "main": 160_000}}))
    client = _client(monkeypatch, document)
    before = client.get("/api/settings").json()
    route = "claudexor::claude=new, claudexor@default::claude=next"
    body = {chain: route, "if_unchanged": {key: before["_meta"]["tokens"][key] for key in (chain, local, pins, windows, tiers)}}
    if explicit_fallback:
        body.update(role_options="fallback", **{pins: {"fallback": ["picked", "neighbor"]}})
    saved = _save(client, body)
    assert saved.status_code == 200, saved.text
    after = client.get("/api/settings").json()
    assert after[chain] == route
    assert json.loads(after[pins]) == {"fallback": ["picked" if explicit_fallback else "", "neighbor"], "main": "own"}
    assert json.loads(after[windows]) == {"fallback": [0, 96_000], "main": 160_000}


@pytest.mark.parametrize("explicit_safety", [False, True])
def test_light_source_change_resets_only_options_that_follow_light(document, monkeypatch, explicit_safety):
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY as accounts, MODEL_CONTEXT_WINDOWS_KEY as windows
    from ouroboros.route_choice import following_route

    light, safety = "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY"
    for key in (accounts, windows, "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "OUROBOROS_ENGINE_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)
    seed = {MAIN: "claudexor::claude=fixture", light: "claudexor::codex=fixture",
            safety: "claudexor::codex=checker" if explicit_safety else "",
            accounts: {"light": "work", "safety": "work", "vision": "independent"},
            windows: {"light": 64_000, "safety": 54_000, "vision": 32_000}}
    document.write_text(json.dumps(seed), encoding="utf-8")
    client = _client(monkeypatch, document)
    endpoint = "/api/owner/safety-model"
    client.app.routes.append(Route(endpoint, api_owner_safety_model, methods=["POST"]))
    first = client.get("/api/settings").json()
    tokens = {key: first["_meta"]["tokens"][key] for key in (MAIN, light, safety, accounts, windows)}
    saved = client.post(endpoint, json={"settings": {light: ""}, "if_unchanged": tokens}, headers=APP)
    assert saved.status_code == 200, saved.text
    after = client.get("/api/settings").json()
    assert following_route("safety", read=after.get) == (seed[safety] if explicit_safety else seed[MAIN], False)
    for key in (accounts, windows):
        assert json.loads(after[key]) == {role: value for role, value in seed[key].items()
                                         if role == "vision" or (role == "safety" and explicit_safety)}
        assert saved.json()["changes"][key]["token"] == after["_meta"]["tokens"][key]


@pytest.mark.parametrize("key,main,rotated,vision,cleared", [
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", 32_000, 96_000, 64_000, 0),
    ("OUROBOROS_MODEL_ACCOUNTS", "launch-main", "rotated-main", "picked-vision", ""),
    ("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "standard", "economy", "fast", ""),
])
def test_models_role_options_save_only_the_named_entry(document, monkeypatch, key, main, rotated, vision, cleared):
    from ouroboros import config, settings_integrity as si
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, model_role_option
    from ouroboros.settings_launch_inputs import role_map_layer_key
    from ouroboros.subagent_runtime import apply_task_start_settings

    slot, marker = "OUROBOROS_MODEL_VISION", role_map_layer_key(key)
    for name in MODEL_ROLE_OPTION_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, json.dumps({"main": main}))
    document.write_text(json.dumps({slot: "claudexor::codex=fixture", "OUROBOROS_MODEL_SAFETY": "fixture/safety",
                                    "TOTAL_BUDGET": 20}), encoding="utf-8")
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    endpoint = "/api/owner/safety-model"
    client.app.routes.append(Route(endpoint, api_owner_safety_model, methods=["POST"]))

    def shown():
        return client.get("/api/settings").json()

    def press(read, entry):
        conditions = {name: read["_meta"]["tokens"][name] for name in (slot, key)}
        return client.post(endpoint, json={"settings": {key: entry}, "role_options": "vision",
                                           "if_unchanged": conditions}, headers=APP)

    before = shown()
    assert json.loads(before[key]) == {"main": main}
    assert "vision" not in before["_meta"]["role_options_saved"].get(key, [])
    invalid = press(before, {"main": main, "vision": vision})  # old full projection with a false scoped claim
    assert invalid.status_code == 400 and not invalid.json()["saved"] and key not in _stored(document)
    picked = press(before, {"vision": vision})
    assert picked.status_code == 200, picked.text
    saved = _stored(document)
    if vision == "fast":
        assert json.loads(saved[key]) == {"vision": None} and saved["_role_acceleration"] == {"vision": vision}
    assert json.loads(config.role_tier_document(saved)[key]) == {"vision": vision} and saved[marker] is True
    assert shown()["_meta"]["role_options_saved"][key] == ["vision"]
    assert picked.json()["changes"][key]["token"] == shown()["_meta"]["tokens"][key]
    assert _save(client, {"TOTAL_BUDGET": 21}).status_code == 200

    worker_env = dict(os.environ)
    boot = si.worker_launch_inputs()
    with _process_environ(worker_env):
        si.bind_worker_launch_inputs(boot)
        with si.task_settings_scope(apply_task_start_settings()):
            assert model_role_option(key, "main") == main and model_role_option(key, "vision") == vision
    earlier, successor = shown(), si.successor_settings_environ()
    successor[key] = json.dumps({"main": rotated, "vision": vision})
    with _process_environ(successor):
        before_clear = shown()
        assert json.loads(before_clear[key]) == {"main": rotated, "vision": vision}
        bytes_before = document.read_bytes()
        stale = press(earlier, {"vision": cleared})
        assert stale.status_code == 409 and document.read_bytes() == bytes_before, stale.text
        clear = press(before_clear, {"vision": cleared})
        assert clear.status_code == 200, clear.text
        assert json.loads(_stored(document)[key]) == {"vision": cleared}
        assert json.loads(shown()[key]) == {"main": rotated, "vision": cleared}
        unlayer = _save(client, {"unset": [key], "if_unchanged": {key: shown()["_meta"]["tokens"][key]}})
        assert unlayer.status_code == 200 and key not in _stored(document) and marker not in _stored(document)
        assert json.loads(shown()[key]) == {"main": rotated, "vision": vision}
        # A legacy unmarked whole-map request still closes the map, even when it takes the empty value.
        whole = client.post(endpoint, json={"settings": {key: {}}}, headers=APP)
        assert whole.status_code == 200, whole.text
        assert marker not in _stored(document) and json.loads(shown()[key]) == {}
        edit_whole = press(shown(), {"vision": vision})
        assert edit_whole.status_code == 200 and marker not in _stored(document), edit_whole.text
        assert json.loads(shown()[key]) == {"vision": vision}  # scope of the old whole map did not change
        reverted = _save(client, {"unset": [key], "if_unchanged": {key: shown()["_meta"]["tokens"][key]}})
        assert reverted.status_code == 200 and key not in _stored(document), reverted.text
        assert json.loads(shown()[key]) == {"main": rotated, "vision": vision}


def test_engine_editor_removes_only_the_chosen_launch_row(document, monkeypatch):
    from ouroboros import config, remote_engines
    from ouroboros.settings_launch_inputs import list_layer_key

    key = remote_engines.ENGINE_CONNECTIONS_KEY
    a = {"name": "build", "ssh_host": "build.invalid"}
    b = {"name": "studio", "ssh_host": "studio.invalid", "trusted": True}
    rotated = dict(b, ssh_host="rotated.invalid")
    document.write_text(json.dumps({"TOTAL_BUDGET": 20, "OUROBOROS_MODEL_SAFETY": "fixture/safety"}), encoding="utf-8")
    monkeypatch.setenv(key, json.dumps([a, b]))
    monkeypatch.setattr(remote_engines, "retire", lambda *_a, **_kw: False)
    client = _client(monkeypatch, document, project=True)

    def shown():
        return client.get("/api/settings").json()

    def edit(rows, view):
        return _save(client, {key: rows, "if_unchanged": {key: view["_meta"]["tokens"][key]}})

    original = shown()
    assert original[key] == [a, b]
    removed = edit([b], original)
    assert removed.status_code == 200, removed.text
    saved = _stored(document)
    assert saved[key] == [] and saved[list_layer_key(key)] == {"choices": {"build": None}}
    assert not json.loads(saved[remote_engines.TRUST_KEY])
    prior, before = shown(), document.read_bytes()
    monkeypatch.setenv(key, json.dumps([a, rotated]))
    assert shown()[key] == [rotated]
    stale = edit([], prior)
    assert stale.status_code == 409 and document.read_bytes() == before
    last = edit([], shown())
    assert last.status_code == 200 and config.load_settings()[key] == [], last.text
    assert _stored(document)[list_layer_key(key)] == {"choices": {"build": None, "studio": None}}
    # A complete replacement names its own list and does not inherit another launch row.
    whole = _save(client, {key: [a]})
    assert whole.status_code == 200 and list_layer_key(key) not in _stored(document), whole.text
    assert config.load_settings()[key] == [a]


def test_models_fallback_move_carries_positional_options_without_saving_a_launch_sibling(document, monkeypatch):
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY as windows, MODEL_ROLE_OPTION_KEYS

    chain = "OUROBOROS_MODEL_FALLBACKS"
    document.write_text(json.dumps({chain: "fixture/a, fixture/b", "OUROBOROS_MODEL_SAFETY": "fixture/safety",
                                    "TOTAL_BUDGET": 20}), encoding="utf-8")
    monkeypatch.setenv(windows, '{"main":32000,"fallback":[48000,64000]}')
    client = _client(monkeypatch, document)
    shown = client.get("/api/settings").json()
    tokens = {key: shown["_meta"]["tokens"][key] for key in (chain, "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS)}
    assert json.loads(shown[windows]) == {"main": 32_000, "fallback": [48_000, 64_000]}
    answer = _save(client, {chain: "fixture/b, fixture/a", windows: {"fallback": [64_000, 48_000]},
                            "role_options": "fallback", "if_unchanged": tokens})
    assert answer.status_code == 200, answer.text
    assert json.loads(_stored(document)[windows]) == {"fallback": [64_000, 48_000]}
    monkeypatch.setenv(windows, '{"main":96000,"fallback":[48000,64000]}')
    after = client.get("/api/settings").json()
    assert after[chain] == "fixture/b, fixture/a"
    assert json.loads(after[windows]) == {"main": 96_000, "fallback": [64_000, 48_000]}


def test_models_explicit_default_keeps_the_common_fast_and_launch_choices_in_untouched_roles(document, monkeypatch):
    from ouroboros import config
    from ouroboros.colab_bootstrap import build_colab_settings
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy
    from ouroboros.model_slots import model_role_option

    slot, light = "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_LIGHT"
    document.write_text(json.dumps({legacy: "fast", MAIN: "fixture/main", light: "fixture/light", slot: "fixture/vision",
                                    "OUROBOROS_MODEL_SAFETY": "fixture/safety", "TOTAL_BUDGET": 20}), encoding="utf-8")
    monkeypatch.setenv(tiers, '{"main":"standard"}')
    client = _client(monkeypatch, document)
    endpoint = "/api/owner/safety-model"
    client.app.routes.append(Route(endpoint, api_owner_safety_model, methods=["POST"]))
    shown = client.get("/api/settings").json()
    assert all(json.loads(shown[tiers])[role] == value for role, value in {"main": "standard", "light": "fast", "vision": "fast"}.items())
    tokens = {key: shown["_meta"]["tokens"][key] for key in (slot, tiers)}
    saved = client.post(endpoint, json={"role_options": "vision", "settings": {tiers: {"vision": ""}},
                                        "if_unchanged": tokens}, headers=APP)
    assert saved.status_code == 200, saved.text
    assert _stored(document)[legacy] is None and json.loads(_stored(document)[tiers]) == {"vision": ""}
    monkeypatch.setenv(tiers, '{"main":"economy","vision":"standard"}')
    colab = build_colab_settings({}, existing=_stored(document))
    assert colab[legacy] == "fast" and json.loads(colab[tiers]) == {"vision": ""}
    for settings in (config.load_settings(), config.settings_of_document(colab)):
        assert [model_role_option(tiers, role, settings=settings) for role in ("main", "light", "vision")] == ["economy", "fast", ""]


@pytest.mark.parametrize("key,launch,chosen", [
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", {"main": 32_000, "fallback": [0, 48_000]}, {"main": 65_000}),
    ("OUROBOROS_MODEL_ACCOUNTS", {"vision": "launch-profile"}, {"vision": "chosen-profile"}),
    ("OUROBOROS_MANUAL_PRICING", {"openai::gpt-x": {"input": 2, "cache_read": 0.5, "output": 10}}, {}),
    ("OUROBOROS_SKILL_SOURCE_SUGGESTIONS", [{"name": "Launch", "url": "https://example.invalid/launch"}], []),
    pytest.param(COMPUTERS, {"helper": "studio"}, {"helper": "local"}, id="helper-computers"),
])
def test_unset_recovers_structured_launch_input_after_save_and_process_handoff(document, monkeypatch, key, launch, chosen):
    from ouroboros import config, settings_integrity as si
    from ouroboros.remote_placement import resolve_computer
    from ouroboros.subagent_runtime import apply_task_start_settings

    seed = {"TOTAL_BUDGET": 20, "OUROBOROS_MODEL_SAFETY": "fixture/safety"}
    if key == COMPUTERS:
        seed[ENGINE] = "default-box"
    document.write_text(json.dumps(seed), encoding="utf-8")
    operator = json.dumps(launch)
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, operator)
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    before = client.get("/api/settings").json()
    assert json.loads(before[key]) == launch
    route = {"kind": "agent_session", "target_id": "claude"}
    if key == COMPUTERS:
        assert resolve_computer("helper", route, before) == ("studio", "agent", "")
    older_worker = dict(os.environ)
    save = _save(client, {key: json.dumps(chosen), "if_unchanged": {key: before["_meta"]["tokens"][key]}})
    assert save.status_code == 200 and key in save.json()["changes"], save.text
    saved = _stored(document)
    assert json.loads(saved[key]) == chosen
    assert json.loads(config.load_settings()[key]) == chosen
    if key == COMPUTERS:
        assert resolve_computer("helper", route, config.load_settings()) == ("", "agent", "")
    assert operator not in document.read_text(encoding="utf-8")
    assert _save(client, {"TOTAL_BUDGET": 21}).status_code == 200
    worker_env, birth, successor = dict(os.environ), si.worker_launch_inputs(), si.successor_settings_environ()
    # Captured while the document still shadows the variable; map keys and separators may already be canonical.
    assert json.loads(birth[key]) == json.loads(successor[key]) == launch
    for inherited in (worker_env, older_worker):
        record = json.loads(inherited[si.PROJECTED_SETTINGS_ENV])
        assert key not in record.get("_shadowed_cap_inputs", {})

    with _process_environ(successor):
        config.apply_settings_to_env(config.load_settings())
        assert json.loads(config.load_settings()[key]) == chosen  # Restart did not drop the choice
        if key == COMPUTERS:
            assert resolve_computer("helper", route) == ("", "agent", "")
        current = client.get("/api/settings").json()
        undo = _save(client, {"unset": [key], "if_unchanged": {key: current["_meta"]["tokens"][key]}})
        assert undo.status_code == 200 and key in undo.json()["changes"], undo.text
        assert key not in _stored(document)
        assert json.loads(client.get("/api/settings").json()[key]) == launch
        if key == COMPUTERS:
            assert resolve_computer("helper", route) == ("studio", "agent", "")
    assert json.loads(config.load_settings()[key]) == launch  # old server still holding the saved mirror
    for inherited in (worker_env, older_worker):
        with _process_environ(inherited):
            si.bind_worker_launch_inputs(birth)
            started = apply_task_start_settings()
            assert json.loads(started.settings[key]) == launch
            if key == "OUROBOROS_MODEL_CONTEXT_WINDOWS":
                from ouroboros.model_slots import model_role_option

                assert model_role_option(key, "main") == 32_000
            elif key == "OUROBOROS_MODEL_ACCOUNTS":
                from ouroboros.model_slots import model_role_option

                assert model_role_option(key, "vision", model="claudexor::codex=fixture", use_local=False) == "launch-profile"
            elif key == "OUROBOROS_MANUAL_PRICING":
                from ouroboros.manual_pricing import manual_pricing

                assert manual_pricing("openai::gpt-x", provider="openai") == (2, 0.5, None, 10)
            elif key == COMPUTERS:
                with si.task_settings_scope(started):
                    assert resolve_computer("helper", route) == ("studio", "agent", "")
                    assert resolve_computer("helper", route, requested="local") == ("", "request", "")
                    assert resolve_computer("other", route) == ("default-box", "settings", "")
                    assert resolve_computer("other", route, agent_only=True) == ("", "none", "")
            else:
                from ouroboros.skill_sources import source_suggestions

                assert source_suggestions(si.skill_settings(), [])[0]["url"] == launch[0]["url"]


@pytest.mark.parametrize("key,former,launch", [
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", 65_000, 32_000),
    ("OUROBOROS_MODEL_ACCOUNTS", "saved-checker-pin", "launch-checker-pin"),
])
def test_low_level_settings_writer_still_refuses_to_change_the_supervisors_window_on_unset(document, monkeypatch,
                                                                                            key, former, launch):
    from ouroboros import config, settings_integrity as si
    from ouroboros.safety_config import SupervisorOwnerRefusal

    prior = json.dumps({key: {"safety": former}})
    document.write_text(prior, encoding="utf-8")
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setenv(key, json.dumps({"safety": launch}))
    config.apply_settings_to_env(config.load_settings())
    with pytest.raises(SupervisorOwnerRefusal, match="owner-controlled"):
        config.prepare_settings_for_persist({}, unset=[key])
    assert document.read_text(encoding="utf-8") == prior


@pytest.mark.parametrize("key,launch,edited,getter,expected", [
    ("MCP_TOOL_TIMEOUT_SEC", "120", 15, "get_mcp_tool_timeout_sec", 120),
    ("OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS", "false", "true", "get_trust_native_seeded_skills", False),
    ("OUROBOROS_STARTER_SKILLS_TURN_ON", "off", "true", "get_starter_skills_turn_on", False),
])
def test_undo_updates_live_readers_even_before_worker_adopts_new_task(document, monkeypatch, key, launch, edited, getter, expected):
    from ouroboros import config, settings_integrity as si

    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, launch)
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    before = client.get("/api/settings").json()[key]
    saved = _save(client, {key: edited})
    assert saved.status_code == 200 and getattr(config, getter)() != expected
    inherited, inputs = dict(os.environ), si.worker_launch_inputs()
    undone = _save(client, _undo_body(key, saved))
    assert undone.status_code == 200 and undone.json()["changes"][key]["new"] == before
    with _process_environ(inherited):
        si.bind_worker_launch_inputs(inputs)
        assert config.load_settings()[key] == before
        assert getattr(config, getter)() == expected
        document.write_text("{unknown", encoding="utf-8")
        assert getattr(config, getter)() != expected  # absence has not been established


@pytest.mark.parametrize("key,original,value", [(MODE, "off", "swarm"), (TOOL, "420", 900)])
def test_single_field_writer_projects_its_choice_without_stealing_launch_inputs(document, monkeypatch, key, original, value):
    from ouroboros import config, settings_integrity as si
    from ouroboros.gateway.owner_effort import api_owner_subagents_mode
    from ouroboros.tools.control_runtime import _set_tool_timeout

    document.write_text('{"TOTAL_BUDGET": 20}', encoding="utf-8")
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(key, original)
    monkeypatch.setenv(OBJECTIVE, "other launch input")
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    # The first ordinary save leaves another launch input shadowed. The dedicated writer must keep its evidence intact.
    assert _save(client, {OBJECTIVE: "other effective value"}).status_code == 200
    if key == MODE:
        client.app.routes.append(Route("/api/owner/subagents-mode", api_owner_subagents_mode, methods=["POST"]))
        edited = client.post("/api/owner/subagents-mode", json={"mode": value}, headers=APP)
        assert edited.status_code == 200, edited.text
    else:
        assert _set_tool_timeout(None, value).startswith("OK:")
    assert os.environ[key] == str(value) and os.environ[OBJECTIVE] == "other effective value"
    assert si.worker_launch_inputs()[OBJECTIVE] == "other launch input"
    assert si.worker_launch_inputs()[key] == original
    token = client.get("/api/settings").json()["_meta"]["tokens"][key]
    undone = _save(client, {"unset": [key], "if_unchanged": {key: token}})
    assert undone.status_code == 200, undone.text
    assert os.environ[key] == original and key not in _stored(document)


@pytest.mark.parametrize("original", [None, "de"])
def test_language_writer_keeps_only_real_launch_input_after_repeated_choice(document, monkeypatch, original):
    from ouroboros import config, i18n_memory, settings_integrity as si
    from ouroboros.gateway import ui_i18n
    from ouroboros.subagent_runtime import apply_task_start_settings

    key = "OUROBOROS_UI_LANGUAGE"
    monkeypatch.delenv(key, raising=False)
    if original is not None:
        monkeypatch.setenv(key, original)
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setattr(ui_i18n, "_broadcast", lambda *_a: True)
    monkeypatch.setattr(ui_i18n, "_notify", lambda *_a: None)
    config.apply_settings_to_env(config.load_settings())
    for _ in range(2):  # the second call takes the no-settings-write branch
        status, body = ui_i18n.choose_language(document.parent, {"language": "fr"})
        assert status == 200 and body["language"] == _stored(document)[key] == i18n_memory.current_language() == "fr"
    birth, successor = si.worker_launch_inputs(), si.successor_settings_environ()
    assert birth.get(key) == successor.get(key) == original
    with _process_environ(dict(os.environ)):
        si.bind_worker_launch_inputs(birth)
        assert apply_task_start_settings().settings[key] == i18n_memory.current_language() == "fr"
    with _process_environ(successor):
        config.apply_settings_to_env(config.load_settings())
        assert i18n_memory.current_language() == "fr"
        si.drop_projection(os.environ)
        assert os.environ.get(key) == original


def test_context_writer_projects_the_disk_choice_not_an_operator_input(document, monkeypatch):
    from ouroboros import config, settings_integrity as si
    from ouroboros.gateway import settings
    from ouroboros.subagent_runtime import apply_task_start_settings

    mode, marker = "OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW"
    document.write_text('{"TOTAL_BUDGET": 20}', encoding="utf-8")
    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(mode, "nano")  # matches the new choice; the launch text cannot author it
    monkeypatch.setenv(marker, "false")
    monkeypatch.setattr(settings, "record_context_mode_change", lambda *_a, **_k: None)
    client = _client(monkeypatch, document)
    client.app.routes.append(Route("/api/owner/context-mode", settings.api_owner_context_mode, methods=["POST"]))
    for _ in range(2):
        edited = client.post("/api/owner/context-mode", json={"mode": "nano"}, headers=APP)
        assert edited.status_code == 200 and edited.json()["cognition"]["context_mode"] == "nano"
    assert (_stored(document)[mode], _stored(document)[marker]) == ("nano", "false")
    birth = si.worker_launch_inputs()
    assert {mode, marker}.isdisjoint(birth)
    with _process_environ(dict(os.environ)):
        si.bind_worker_launch_inputs(birth)
        si.drop_projection(os.environ)
        assert {mode, marker}.isdisjoint(os.environ)
        assert config.get_owner_context_mode() == "nano"
        assert apply_task_start_settings().settings[mode] == "nano"


def test_worker_uses_spawners_new_independent_input_even_with_an_older_forkserver(document, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, bind_worker_launch_inputs, worker_launch_inputs
    from ouroboros.subagent_runtime import apply_task_start_settings

    document.write_text(json.dumps({REGION: "global_en"}), encoding="utf-8")
    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(REGION, "cn_zh")
    config.apply_settings_to_env(config.load_settings())
    forkserver = dict(os.environ)
    # Different bytes from the known mirror are a genuinely changed input.
    monkeypatch.setenv(REGION, "CN_ZH")
    inputs = worker_launch_inputs()
    document.write_text("{}", encoding="utf-8")
    with _process_environ(forkserver):
        bind_worker_launch_inputs(inputs)
        assert apply_task_start_settings().settings[REGION] == "CN_ZH"


@pytest.mark.parametrize("marked", [False, True], ids=["old-unmarked-mirror", "known-empty-projection"])
def test_equal_saved_and_launch_text_needs_provenance_to_survive_unset(document, monkeypatch, marked):
    from ouroboros import config
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, worker_launch_inputs

    document.write_text(json.dumps({REGION: "cn_zh"}), encoding="utf-8")
    monkeypatch.setenv(REGION, "cn_zh")
    if marked:
        monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    config.apply_settings_to_env(config.load_settings())
    assert worker_launch_inputs().get(REGION) == ("cn_zh" if marked else None)
    client = _client(monkeypatch, document, project=True)
    token = client.get("/api/settings").json()["_meta"]["tokens"][REGION]
    response = _save(client, {"unset": [REGION], "if_unchanged": {REGION: token}})
    assert response.status_code == 200 and REGION not in _stored(document)
    assert config.load_settings()[REGION] == ("cn_zh" if marked else "")


def test_a_worker_started_while_a_model_limit_was_saved_reads_the_launch_limit_after_undo(document, monkeypatch):
    """#5229, an immediate number: every process reads the requests-at-once limit from the document on each call, so a
    saved 5 applies at once; after Undo a worker started while 5 was saved reads the launch 2, never its own mirror."""
    from ouroboros import config, model_concurrency
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV
    from ouroboros.settings_scales import MODEL_CAP_KEY

    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(MODEL_CAP_KEY, "2")
    config.apply_settings_to_env(config.load_settings())
    assert model_concurrency._chosen_cap() == 2
    client = _client(monkeypatch, document, project=True)
    edited = _save(client, {MODEL_CAP_KEY: 5})
    assert edited.status_code == 200, edited.text
    assert model_concurrency._chosen_cap() == 5
    worker = dict(os.environ)
    token = edited.json()["changes"][MODEL_CAP_KEY]["token"]
    assert _save(client, {"unset": [MODEL_CAP_KEY], "if_unchanged": {MODEL_CAP_KEY: token}}).status_code == 200
    assert model_concurrency._chosen_cap() == 2
    with _process_environ(worker):
        assert model_concurrency._chosen_cap() == 2
        document.write_text("{not readable", encoding="utf-8")
        assert model_concurrency._chosen_cap() == 5  # unknown is not absence
        document.unlink()
        assert model_concurrency._chosen_cap() == 2


def test_undo_restores_a_stored_zero_budget_only_with_its_receipts_proof(document, monkeypatch):
    """#5233: a budget stored at 0 is a value Undo must bring back, while a new save of 0 stays refused. A read token
    names a value, never a transition, so only the change receipt's proof restores it, once, under the change's token
    and old value. A malformed or other value, another proof or a repeat is refused and writes nothing; an unrelated
    or failed write keeps the proof, and a commit whose receipt could not be taken ends it."""
    from ouroboros.gateway import owner_settings

    document.write_text(json.dumps({"TOTAL_BUDGET": 0}), encoding="utf-8")
    client = _client(monkeypatch, document)
    change = _save(client, {"TOTAL_BUDGET": 10}).json()["changes"]["TOTAL_BUDGET"]
    assert change["old"] == 0 and change["new"] == 10 and change["token"] and change["undo"]

    def undo(value=0, proof=change["undo"], token=change["token"]):
        return _save(client, {"TOTAL_BUDGET": value, "if_unchanged": {"TOTAL_BUDGET": token},
                              "undo": {"TOTAL_BUDGET": proof}})

    assert _save(client, {DAILY: 4}).status_code == 200
    read_token = client.get("/api/settings").json()["_meta"]["tokens"]["TOTAL_BUDGET"]
    assert read_token == change["token"]
    assert _save(client, {"TOTAL_BUDGET": 0}).status_code == 400
    for value in (0, "0", -1, True, None, "NaN", "-inf", 10**400):
        refused = _save(client, {"TOTAL_BUDGET": value, "if_unchanged": {"TOTAL_BUDGET": read_token}})
        assert refused.status_code == 400 and refused.json()["saved"] is False
    assert all(undo(value).status_code == 400 for value in (True, None, "NaN", "-inf", "x", -(10**400)))
    for malformed in (None, [], {}, {"TOTAL_BUDGET": None}):
        refused = _save(client, {"TOTAL_BUDGET": 0, "if_unchanged": {"TOTAL_BUDGET": read_token}, "undo": malformed})
        assert refused.status_code == 400 and refused.json()["saved"] is False
    assert _save(client, {"TOTAL_BUDGET": 0, "undo": {"TOTAL_BUDGET": change["undo"]}}).status_code == 400
    per_task_token = client.get("/api/settings").json()["_meta"]["tokens"][PER_TASK]
    assert _save(client, {PER_TASK: 0, "if_unchanged": {PER_TASK: per_task_token},
                          "undo": {PER_TASK: change["undo"]}}).status_code == 409  # not that key's proof
    assert undo(-1).status_code == 409 and undo(proof="f" * 32).status_code == 409
    stored = document.read_bytes()
    with monkeypatch.context() as fault:
        fault.setattr(owner_settings, "write_text_atomic", _refuse)
        assert undo().json()["saved"] is False and document.read_bytes() == stored
    restored = undo()
    assert restored.status_code == 200, restored.text
    assert _stored(document)["TOTAL_BUDGET"] == 0 and "undo" not in restored.json()["changes"]["TOTAL_BUDGET"]
    again = undo()
    assert again.status_code == 409 and again.json()["code"] == "settings_changed_elsewhere"

    change = _save(client, {"TOTAL_BUDGET": 10}).json()["changes"]["TOTAL_BUDGET"]
    with monkeypatch.context() as fault:
        fault.setattr(owner_settings, "_committed_changes", _refuse)
        assert _save(client, {DAILY: 6}).json()["receipt"] == "unavailable"
    assert undo(proof=change["undo"], token=change["token"]).status_code == 200
    assert _stored(document)["TOTAL_BUDGET"] == 0


def test_per_task_budget_undo_is_local_to_its_key_and_server_process(document, monkeypatch):
    from ouroboros.gateway import owner_settings

    document.write_text(json.dumps({PER_TASK: 0, "TOTAL_BUDGET": 0}), encoding="utf-8")
    client = _client(monkeypatch, document)
    saved = _save(client, {PER_TASK: 13})
    assert saved.status_code == 200, saved.text
    inverse = _undo_body(PER_TASK, saved)
    assert PER_TASK in inverse["undo"] and inverse[PER_TASK] == 0
    assert _save(client, {PER_TASK: 0, "if_unchanged": inverse["if_unchanged"]}).status_code == 400
    assert _save(client, {**inverse, "TOTAL_BUDGET": 0}).status_code == 400  # no blanket exemption
    with monkeypatch.context() as restart:
        restart.setattr(owner_settings, "_undo_proofs", {})  # same bytes and their read token, another process
        unavailable = _save(client, inverse)
        assert unavailable.status_code == 409 and unavailable.json()["reason_code"] == "settings_undo_unavailable"
        assert _stored(document)[PER_TASK] == 13
    assert _save(client, inverse).status_code == 200
    assert _stored(document) == {PER_TASK: 0, "TOTAL_BUDGET": 0}


def test_a_stored_negative_budget_outlives_saves_and_launches_and_a_newer_change_ends_its_proof(document, monkeypatch):
    """#5233: a stored -5 stays stored and in force through an unrelated save and under a different launch value.
    After 20, 5 and 20 again the token of 20 matches once more, but the change after the first spent its proof, so
    Undo refuses instead of writing -5 over the newer edit."""
    from ouroboros import config
    from ouroboros.gateway import owner_settings, settings

    document.write_text(json.dumps({"TOTAL_BUDGET": " -5 "}), encoding="utf-8")
    monkeypatch.setenv("TOTAL_BUDGET", "30")
    client = _client(monkeypatch, document)
    assert _save(client, {DAILY: 4}).status_code == 200
    assert _stored(document)["TOTAL_BUDGET"] == " -5 " and config.load_settings()["TOTAL_BUDGET"] == -5
    with monkeypatch.context() as fault:
        fault.setattr(settings, "_apply_settings_save_side_effects", _refuse)
        warned = _save(client, {"TOTAL_BUDGET": 20})
    assert warned.status_code == 500 and warned.json()["saved"] is True
    assert warned.json()["post_commit_failed"] == "hot-reload"
    offered = warned.json()["changes"]["TOTAL_BUDGET"]

    def undo(change):
        return _save(client, {"TOTAL_BUDGET": change["old"], "if_unchanged": {"TOTAL_BUDGET": change["token"]},
                              "undo": {"TOTAL_BUDGET": change["undo"]}})

    assert undo(offered).status_code == 200
    assert _stored(document)["TOTAL_BUDGET"] == " -5 " and config.load_settings()["TOTAL_BUDGET"] == -5
    first = _save(client, {"TOTAL_BUDGET": 20}).json()["changes"]["TOTAL_BUDGET"]
    assert first["old"] == -5 and first["undo"]
    with monkeypatch.context() as fault:
        fault.setattr(owner_settings, "_committed_changes", _refuse)
        moved = _save(client, {"TOTAL_BUDGET": 5})
    assert moved.status_code == 200 and moved.json()["receipt"] == "unavailable"
    assert _stored(document)["TOTAL_BUDGET"] == 5
    assert _save(client, {"TOTAL_BUDGET": 20}).status_code == 200
    assert client.get("/api/settings").json()["_meta"]["tokens"]["TOTAL_BUDGET"] == first["token"]
    stale = undo(first)
    assert stale.status_code == 409 and stale.json()["code"] == "settings_changed_elsewhere"
    assert _stored(document)["TOTAL_BUDGET"] == 20
