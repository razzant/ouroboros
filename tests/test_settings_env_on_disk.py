"""Which environment values may become file content, and which never may.

Settings travel in both directions: `apply_settings_to_env` projects the document
into `os.environ` so subprocesses inherit it, and `load_settings` overlays the
environment onto keys the file does not mention. That overlay is what lets a
benchmark or an operator forward a value for one run without editing anyone's
settings; it is also how a forwarded value can end up PERSISTED as an owner
decision by an unrelated save. Owner decision (spec 4.3.7, answer A): the current
split stands, and these tests are the record of it.

The split has three parts:

1. **Alias keys are never written.** A key that exists only as backwards
   compatibility for the environment (`OUROBOROS_MODEL_FALLBACK`, singular) is
   read where it is read and is not part of the settings vocabulary, so no save
   can put it on disk under either name.
2. **A canonical env value may be pinned by an EXPLICIT write.** `load_settings`
   returns it, and a caller that deliberately saves what it loaded persists it.
   That is the owner's escape hatch and stays available.
3. **...except for the keys that are disk-authored, where silence stays silence.**
   `_DISK_AUTHORED_SETTINGS` (the two context-mode keys, both safety levels, checker, owner rules, the
   desktop keep-running consent and the sum for each month) and `ENDPOINT_AUTHORED_SETTINGS` (the install-time
   facts) are ratchet, consent, money or provenance surfaces: an environment value there is
   not an owner decision, so it is neither
   read into the document nor projected back out of one the file does not carry.
   `_settings_file_value` reads DISK ONLY for the same reason — a ratchet whose
   "previous value" came from the environment would let any subprocess open the
   gate by exporting the value it wants to move away from.
"""

from __future__ import annotations

import json
import os

import pytest


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACK", raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()
    yield settings_path
    cfg.reset_runtime_mode_baseline_for_tests()


@pytest.mark.parametrize("provenance", ["echo", "digest", "changed", "unmarked"])
def test_retiring_a_catalog_mirror_requires_its_own_projection_proof(isolated_settings, provenance):
    from ouroboros import config
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV, _value_digest
    from tests.review_pool_rosters import packet_pool

    key, old = "OUROBOROS_SUBAGENTS", packet_pool(["vendor/old"])
    current = packet_pool(["vendor/operator"]) if provenance == "changed" else old
    env = {key: current, PROJECTED_PROPOSALS_ENV: json.dumps({key: old} if provenance == "echo" else {}),
           PROJECTED_SETTINGS_ENV: json.dumps({key: _value_digest(old)} if provenance in {"digest", "changed"} else {})}
    # Equality with the CURRENT document is not provenance: an unmarked operator input must survive.
    isolated_settings.write_text(json.dumps({key: current}))
    config.apply_settings_to_env({key: packet_pool(["vendor/new"])}, environ=env)
    assert env.get(key) == (None if provenance in {"echo", "digest"} else current)
    assert key not in json.loads(env[PROJECTED_PROPOSALS_ENV])
    assert key not in json.loads(env[PROJECTED_SETTINGS_ENV])


def test_the_singular_fallback_alias_is_read_from_env_and_never_reaches_disk(
        isolated_settings, monkeypatch):
    """The env-only alias: a live benchmark contract on the read side, invisible on
    the write side. It is not in the settings vocabulary, so no save can persist it,
    and it does not silently become a value for the canonical plural key either."""
    from ouroboros import config as cfg

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACK", "bench/only-chain")

    assert "OUROBOROS_MODEL_FALLBACK" not in cfg.SETTINGS_DEFAULTS
    assert "OUROBOROS_MODEL_FALLBACK" not in cfg.settings_env_keys()
    assert cfg.parse_fallback_chain() == ["bench/only-chain"], "the read-side alias is live"

    loaded = cfg.load_settings()
    assert "OUROBOROS_MODEL_FALLBACK" not in loaded
    assert loaded["OUROBOROS_MODEL_FALLBACKS"] == (
        cfg.SETTINGS_DEFAULTS["OUROBOROS_MODEL_FALLBACKS"]), "the alias leaked into the slot"

    cfg.save_settings(loaded)
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert "OUROBOROS_MODEL_FALLBACK" not in stored


def test_a_forwarded_canonical_value_is_read_and_can_be_pinned_by_an_explicit_write(
        isolated_settings, monkeypatch):
    """The owner's escape hatch, and the reason a forwarded value is not simply
    ignored: it applies for the run, and a deliberate save makes it durable."""
    from ouroboros import config as cfg

    monkeypatch.setenv("OUROBOROS_MODEL", "forwarded/main")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "17")

    loaded = cfg.load_settings()
    assert loaded["OUROBOROS_MODEL"] == "forwarded/main"
    assert loaded["OUROBOROS_MAX_ROUNDS"] == 17
    assert not isolated_settings.exists(), "reading a forwarded value pinned it"

    cfg.save_settings(loaded)
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert stored["OUROBOROS_MODEL"] == "forwarded/main"
    assert stored["OUROBOROS_MAX_ROUNDS"] == 17


def test_a_stored_value_wins_over_the_environment_for_an_ordinary_key(
        isolated_settings, monkeypatch):
    """The overlay fills SILENCE, it does not override the owner's file."""
    from ouroboros import config as cfg

    isolated_settings.write_text(json.dumps({"OUROBOROS_MODEL": "owner/choice"}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_MODEL", "forwarded/main")

    assert cfg.load_settings()["OUROBOROS_MODEL"] == "owner/choice"


@pytest.mark.parametrize("key,env_value", [
    ("OUROBOROS_CONTEXT_MODE", "nano"),
    ("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "false"),
    ("OUROBOROS_SAFETY_MODE", "off"),
    ("OUROBOROS_MONTHLY_BUDGET_USD", "5"),
])
def test_a_disk_authored_key_is_never_read_out_of_the_environment(
        isolated_settings, monkeypatch, key, env_value):
    """Ratchets, owner rules and consent. An environment value is not authorship, so the
    document never picks one up — otherwise an ordinary load/save round-trip in a
    process whose environment says low/off/true would launder that value onto disk."""
    from ouroboros import config as cfg

    assert key in cfg._DISK_AUTHORED_SETTINGS
    monkeypatch.setenv(key, env_value)

    loaded = cfg.load_settings()
    assert loaded[key] == cfg.SETTINGS_DEFAULTS[key], "an env ratchet value reached the document"

    cfg.save_settings(loaded)
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert key not in stored, "silence did not stay silence"


def test_a_disk_authored_key_is_not_projected_back_out_of_a_silent_file(
        isolated_settings, monkeypatch):
    """The mirror direction: projecting a default the file never carried would
    clobber a legitimately forwarded value (a benchmark runner has no settings.json
    at all), so an unauthored key is left exactly as the environment has it."""
    from ouroboros import config as cfg

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "low")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")

    cfg.apply_settings_to_env(dict(cfg.SETTINGS_DEFAULTS))

    assert os.environ["OUROBOROS_CONTEXT_MODE"] == "low"
    assert os.environ["OUROBOROS_SAFETY_MODE"] == "off"

    # ...and once the FILE carries the key, the file is the authority again.
    isolated_settings.write_text(json.dumps({"OUROBOROS_CONTEXT_MODE": "max"}), encoding="utf-8")
    cfg.apply_settings_to_env(dict(cfg.SETTINGS_DEFAULTS, OUROBOROS_CONTEXT_MODE="max"))
    assert os.environ["OUROBOROS_CONTEXT_MODE"] == "max"


def test_structured_model_settings_keep_json_shape_in_environment(isolated_settings):
    """UI-shaped model role objects stay parseable after process projection."""
    from ouroboros import config as cfg

    projected = {}
    cfg.apply_settings_to_env({
        "OUROBOROS_MODEL_ACCOUNTS": {"main": "", "fallback": ["work", ""]},
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": 131072, "fallback": [0, 65536]},
    }, environ=projected)

    assert json.loads(projected["OUROBOROS_MODEL_ACCOUNTS"]) == {
        "fallback": ["work", ""], "main": "",
    }
    assert json.loads(projected["OUROBOROS_MODEL_CONTEXT_WINDOWS"]) == {
        "fallback": [0, 65536], "main": 131072,
    }
    parsed, _ = cfg.normalize_model_role_options(
        cfg.MODEL_ACCOUNTS_KEY, projected["OUROBOROS_MODEL_ACCOUNTS"])
    assert parsed["fallback"] == ["work", ""]
    assert "'main'" not in projected["OUROBOROS_MODEL_ACCOUNTS"]


def test_install_time_facts_are_disk_only_in_both_directions(isolated_settings, monkeypatch):
    """`ENDPOINT_AUTHORED_SETTINGS` is stricter than the ratchets: those project
    once the file carries them, these never leave disk at all. An environment
    timestamp alone once closed the onboarding window on a fresh install."""
    from ouroboros import config as cfg

    for key in cfg.ENDPOINT_AUTHORED_SETTINGS:
        monkeypatch.setenv(key, "2020-01-01T00:00:00Z")
        assert key not in cfg.settings_env_keys()

    loaded = cfg.load_settings()
    for key in cfg.ENDPOINT_AUTHORED_SETTINGS:
        assert loaded[key] == cfg.SETTINGS_DEFAULTS[key]

    isolated_settings.write_text(
        json.dumps({key: "2026-01-01T00:00:00Z" for key in cfg.ENDPOINT_AUTHORED_SETTINGS}),
        encoding="utf-8")
    cfg.apply_settings_to_env(cfg.load_settings())
    for key in cfg.ENDPOINT_AUTHORED_SETTINGS:
        assert os.environ[key] == "2020-01-01T00:00:00Z", "a disk-only fact was projected"


def test_the_ratchet_previous_value_is_read_from_disk_only(isolated_settings, monkeypatch):
    """`_settings_file_value` is the ratchet's memory. Reading the environment there
    would turn ``max -> low`` into ``low -> low`` and open the gate for any process
    that can export a variable."""
    from ouroboros import config as cfg

    isolated_settings.write_text(json.dumps({"OUROBOROS_CONTEXT_MODE": "max"}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "low")

    assert cfg._settings_file_value("OUROBOROS_CONTEXT_MODE", "max") == "max"
    with pytest.raises(PermissionError, match="OUROBOROS_CONTEXT_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_CONTEXT_MODE": "low"})

    # A key the file does not carry answers the fail-closed default, never the env.
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    assert cfg._settings_file_value("OUROBOROS_SAFETY_MODE", "full") == "full"
    # So does a file that cannot be read (bytes that are not UTF-8, text that is not JSON): no error escapes.
    isolated_settings.write_text(json.dumps({"OUROBOROS_SAFETY_MODE": "light"}), encoding="utf-8")
    assert cfg._settings_file_value("OUROBOROS_SAFETY_MODE", "full") == "light"
    for raw in (b'{"OUROBOROS_SAFETY_MODE": "light"\xff}', b'{"OUROBOROS_SAFETY_MODE": "light"'):
        isolated_settings.write_bytes(raw)
        assert cfg._settings_file_value("OUROBOROS_SAFETY_MODE", "full") == "full"


def test_the_exemption_sets_are_exactly_the_declared_ones():
    """A structural pin so the two exemptions cannot grow or shrink unnoticed: each
    is a decision about who may author a value, not a convenience list."""
    from ouroboros import config as cfg

    assert cfg._DISK_AUTHORED_SETTINGS == (
        "OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW", "OUROBOROS_SAFETY_MODE",
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "OUROBOROS_SAFETY_OWNER_RULES",
        "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_SAFETY_RECHECK",
        "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT", "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING",
        "OUROBOROS_DESKTOP_KEEP_RUNNING", "OUROBOROS_MONTHLY_BUDGET_USD")
    # The gates read a month from the file alone, so no child inherits a limit that none of its gates would keep.
    assert "OUROBOROS_MONTHLY_BUDGET_USD" in cfg.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV
    assert cfg.ENDPOINT_AUTHORED_SETTINGS == frozenset(
        {"OUROBOROS_SUBSCRIPTION_PRESET_VERSION", "OUROBOROS_SUBAGENT_PRESET_RECEIPT",
         "OUROBOROS_ONBOARDING_COMPLETED_AT", "OUROBOROS_ONBOARDING_ATTEMPT_ID",
         "OUROBOROS_ONBOARDING_CONSCIOUSNESS", "OUROBOROS_ONBOARDING_SURFACE",
         "OUROBOROS_ONBOARDING_RESET_STARTERS",
         # The Main chat's choice and tier belong to the composer writers; the routing profile has its own writer.
         "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING",
         "OUROBOROS_MAIN_CHAT_RULES", "OUROBOROS_MODEL_ROUTING",
         # Each trusted engine's silent period, bound to the subject trusted then: its own endpoint alone.
         "OUROBOROS_ENGINE_SILENT_PERIODS",
         # The skill searches the owner confirmed: a save records its confirmation, a posted value is ignored.
         "OUROBOROS_WEBSEARCH_APPROVAL",
         # What the save of a monthly sum writes beside it: its zone, since when it rules, its last raise.
         "OUROBOROS_BUDGET_TIMEZONE", "OUROBOROS_MONTHLY_BUDGET_SINCE", "OUROBOROS_MONTHLY_BUDGET_RAISED_AT"})
    # One writer each, named in a generic save's `ignored_keys`. The language is an ordinary runtime setting
    # otherwise, exported to the environment like the rest; the silent periods stay disk-only (the set above).
    assert cfg.ENDPOINT_WRITTEN_SETTINGS == frozenset({"OUROBOROS_UI_LANGUAGE", "OUROBOROS_ENGINE_SILENT_PERIODS"})
    writer = cfg.ENDPOINT_WRITERS["OUROBOROS_ENGINE_SILENT_PERIODS"]
    assert writer == "POST /api/engine-connections/{name}/silent-period"
    assert "OUROBOROS_UI_LANGUAGE" not in cfg.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV
    assert "OUROBOROS_ENGINE_SILENT_PERIODS" in cfg.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV
    assert cfg.ENDPOINT_AUTHORED_SETTINGS <= cfg.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV
    # The exported set is DERIVED, never hand-kept: a new key exports by default and
    # an exclusion is a decision written into the one list.
    assert set(cfg.settings_env_keys()) == (
        set(cfg.SETTINGS_DEFAULTS) - set(cfg.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV))


_ROW_TEXTS = {"ascii": "Reviews the change and names the risk. " * 13,
              "cyrillic": "Проверяет изменение и называет риск. " * 13,
              "astral": "🦊 сверяет 𝔘 каждую строку. " * 18}


def _catalog(text, rows=50, *, enabled=True):
    from ouroboros.configured_subagents import normalize_configured_subagents

    return normalize_configured_subagents({"enabled": enabled, "items": [
        {"subagent_id": f"row-{i:02d}", "recommended_use": f"{i} {text}", "review_eligible": i % 2 == 0,
         "route": {"kind": "api_model", "target_id": f"openai/model-{i}"}} for i in range(rows)]})[1]


@pytest.mark.parametrize("rows", [26, 50])
@pytest.mark.parametrize("text", list(_ROW_TEXTS.values()), ids=list(_ROW_TEXTS))
def test_the_catalog_rides_no_environment_and_its_document_keeps_it_whole(isolated_settings, rows, text):
    """Rows of free text outgrow one environment entry (Linux execve: 32 pages per string; Windows: 32,767
    characters per variable), so neither the catalog nor a proposal echo of it leaves the document."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import projected_proposals

    raw = _catalog(text, rows)
    isolated_settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": raw}), encoding="utf-8")
    environ: dict = {}
    cfg.apply_settings_to_env(cfg.load_settings(), environ=environ)
    assert "OUROBOROS_SUBAGENTS" not in environ and "OUROBOROS_SUBAGENTS" not in projected_proposals(environ)
    assert max(len(f"{key}={value}".encode("utf-16-le")) // 2 for key, value in environ.items()) < 32767
    assert cfg.load_settings()["OUROBOROS_SUBAGENTS"] == raw


def test_an_earlier_projections_catalog_retires_and_an_operators_stays(isolated_settings, monkeypatch):
    """Only equality with this tree's own echo proves a variable ours; anything else is an operator's input, which
    stands in only for a document that sets no catalog: a saved one, an explicit empty list or a switched-off
    catalog stay the owner's."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, projected_proposals

    raw, operator = _catalog(_ROW_TEXTS["cyrillic"]), _catalog("Operator row.", 1)
    echo = json.dumps({"OUROBOROS_SUBAGENTS": raw, "OUROBOROS_MODEL": "vendor/old-proposal"})
    isolated_settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": raw}), encoding="utf-8")
    settings = cfg.load_settings()
    mirrored = {"OUROBOROS_SUBAGENTS": raw, PROJECTED_PROPOSALS_ENV: echo}
    cfg.apply_settings_to_env(settings, environ=mirrored)
    assert "OUROBOROS_SUBAGENTS" not in mirrored and "OUROBOROS_SUBAGENTS" not in projected_proposals(mirrored)
    for kept in ({"OUROBOROS_SUBAGENTS": operator, PROJECTED_PROPOSALS_ENV: echo}, {"OUROBOROS_SUBAGENTS": raw}):
        value = kept["OUROBOROS_SUBAGENTS"]
        cfg.apply_settings_to_env(settings, environ=kept)
        assert kept["OUROBOROS_SUBAGENTS"] == value and "OUROBOROS_SUBAGENTS" not in projected_proposals(kept)

    monkeypatch.delenv(PROJECTED_PROPOSALS_ENV, raising=False)
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", operator)
    isolated_settings.write_text("{}", encoding="utf-8")
    assert cfg.load_settings()["OUROBOROS_SUBAGENTS"] == operator
    monkeypatch.setenv(PROJECTED_PROPOSALS_ENV, json.dumps({"OUROBOROS_SUBAGENTS": operator}))
    assert cfg.load_settings()["OUROBOROS_SUBAGENTS"] != operator  # our own mirror never stands in
    monkeypatch.delenv(PROJECTED_PROPOSALS_ENV)
    for saved in (raw, json.dumps({"enabled": True, "items": []}), _catalog("Off.", 2, enabled=False)):
        isolated_settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": saved}), encoding="utf-8")
        assert cfg.load_settings()["OUROBOROS_SUBAGENTS"] == saved


def _bare_environ(monkeypatch) -> dict:
    """This test's own process environment: no settings keys and no projection records of this tree."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV

    env = {key: value for key, value in os.environ.items()
           if key not in cfg.SETTINGS_DEFAULTS and key not in (PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV)}
    monkeypatch.setattr(os, "environ", env)
    return env


def test_the_loader_reports_the_choices_it_took_from_the_environment(isolated_settings):
    """``settings_of_document`` reports each valid choice it took from the environment it binds, as it read it: the
    default spelled the operator's way is their choice, normalized; a key the document sets is not taken. The
    projection's record decides ownership from this report (``settings_integrity.note_proposal_projection``)."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import settings_read_environ

    environ = {"OUROBOROS_PRESENCE_MAX_ACTIVE": "02", "OUROBOROS_EFFORT_TASK": "High",
               "OUROBOROS_MODEL": "vendor/model-fixture", "OUROBOROS_TOOL_TIMEOUT_SEC": "450"}
    sources: dict = {}
    with settings_read_environ(environ):
        settings = cfg.settings_of_document({"OUROBOROS_TOOL_TIMEOUT_SEC": 300}, sources_out=sources)
    assert sources == {"OUROBOROS_PRESENCE_MAX_ACTIVE": 2, "OUROBOROS_EFFORT_TASK": "high",
                       "OUROBOROS_MODEL": "vendor/model-fixture"}
    assert settings["OUROBOROS_TOOL_TIMEOUT_SEC"] == 300


def test_an_operator_re_spelling_our_earlier_default_keeps_the_new_value_theirs(isolated_settings, monkeypatch):
    """An earlier projection recorded the default 2 as ours; the operator has since set ``02`` on purpose. The record
    describes the variable this projection found, not the text it writes: the 2 written now is the operator's."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, _value_digest, projected_settings, skill_settings

    key = "OUROBOROS_PRESENCE_MAX_ACTIVE"
    env = _bare_environ(monkeypatch)
    env.update({key: "02", PROJECTED_SETTINGS_ENV: json.dumps({key: _value_digest("2")})})
    cfg.apply_settings_to_env(skill_settings(cfg.load_settings))
    assert env[key] == "2" and key not in projected_settings(env)


@pytest.mark.parametrize(("key", "spelled", "projected", "read"), [
    ("OUROBOROS_PRESENCE_MAX_ACTIVE", "03", "3", 3),
    ("OUROBOROS_PRESENCE_MAX_ACTIVE", "02", "2", 2),  # the default, spelled the operator's way
    ("OUROBOROS_RETURN_REASONING", "off", "False", False),
    ("OUROBOROS_RETURN_REASONING", "true", "True", True),  # the default
    ("OUROBOROS_MODEL_CONTEXT_WINDOWS", '{ "main" : 131072, "fallback" : [ 0, 65536 ] }',
     '{"fallback":[0,65536],"main":131072}', '{"fallback":[0,65536],"main":131072}'),
    ("OUROBOROS_EFFORT_TASK", "High", "high", "high"),
    ("OUROBOROS_MAX_ROUNDS", "inf", "unlimited", "unlimited"),  # its default until a document makes it finite
], ids=["number", "default-number", "boolean", "default-boolean", "json-map", "effort-tier", "unlimited-bound"])
def test_an_operator_variable_the_projection_respells_keeps_its_meaning(isolated_settings, monkeypatch, key, spelled,
                                                                        projected, read):
    """A deployment's own variable means the same through the launcher's projection, the server's after it and the
    setup reads, which never take this tree's mirrors (``skill_settings``): the projection writes it as the loader
    reads it and introduces nothing of ours, the key's default spelled the operator's way included."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import projected_settings, skill_settings

    env = _bare_environ(monkeypatch)
    env[key] = spelled
    for _process in ("launcher", "server"):
        cfg.apply_settings_to_env(skill_settings(cfg.load_settings))
        assert env[key] == projected and key not in projected_settings(env)
    isolated_settings.write_text("{}", encoding="utf-8")  # Finish has saved a document
    assert skill_settings(cfg.load_settings)[key] == read


@pytest.mark.parametrize("case", ["unset", "document", "earlier-record"])
def test_values_the_projection_supplies_stay_ours(isolated_settings, monkeypatch, case):
    """What this tree supplies never passes for an operator's variable: the default of a key no variable sets, the
    document's own value over an operator's spelling of the same, and a value an earlier projection recorded."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, _value_digest, projected_settings, skill_settings

    key = "OUROBOROS_PRESENCE_MAX_ACTIVE"
    env = _bare_environ(monkeypatch)
    if case != "unset":
        env[key] = "03"
    if case == "document":
        isolated_settings.write_text(json.dumps({key: 3}), encoding="utf-8")
    if case == "earlier-record":
        env[PROJECTED_SETTINGS_ENV] = json.dumps({key: _value_digest("03")})
    cfg.apply_settings_to_env(skill_settings(cfg.load_settings))
    assert env[key] == ("3" if case == "document" else "2") and key in projected_settings(env)
